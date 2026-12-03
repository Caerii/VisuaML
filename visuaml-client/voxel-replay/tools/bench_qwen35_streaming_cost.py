"""Measure prefill, streaming-token overhead, and one post-update refresh."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_cache_migration_cost import TEXT
from qwen35_streaming_partial import StreamingPartialPrefill

PREFIX, DECODE, BOUNDARY, LR = 64, 32, 20, .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    ids = tok(TEXT, add_special_tokens=False).input_ids
    initial = torch.tensor([ids[:PREFIX]])
    extended = torch.tensor([ids[:PREFIX+DECODE]])
    def prefill(tokens):
        return model(input_ids=tokens, use_cache=True, logits_to_keep=1).past_key_values
    with torch.no_grad():
        prefill(initial)
        start = time.perf_counter(); normal_cache = prefill(initial); normal_initial = time.perf_counter()-start
        start = time.perf_counter(); stream = StreamingPartialPrefill.capture(model, initial, BOUNDARY); stream_initial = time.perf_counter()-start
        times = {'normal': [], 'streaming': []}
        max_before = 0.
        for i, token in enumerate(ids[PREFIX:PREFIX+DECODE]):
            t = torch.tensor([[token]])
            outputs = {}
            for arm in (('normal', 'streaming') if i % 2 == 0 else ('streaming', 'normal')):
                start = time.perf_counter()
                if arm == 'normal':
                    out = model(input_ids=t, past_key_values=normal_cache, use_cache=True, logits_to_keep=1)
                    normal_cache, outputs[arm] = out.past_key_values, out.logits
                else:
                    outputs[arm] = stream.advance(t)
                times[arm].append(time.perf_counter()-start)
            max_before = max(max_before, float((outputs['normal']-outputs['streaming']).abs().max()))
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    parameter.requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
    loss = model(input_ids=initial, labels=initial, use_cache=False).loss
    loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        start = time.perf_counter(); stream.refresh(); refresh = time.perf_counter()-start
        start = time.perf_counter(); rebuilt = prefill(extended); full = time.perf_counter()-start
        streaming_cache = stream.cache_copy()
        cache_gap = 0.
        for left, right in zip(streaming_cache.layers, rebuilt.layers):
            for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                a, b = getattr(left, field, None), getattr(right, field, None)
                if a is None and b is None:
                    continue
                if a is None or b is None or a.shape != b.shape:
                    raise ValueError(f'cache mismatch: {field}')
                cache_gap = max(cache_gap, float((a-b).abs().max()))
        after_gaps, agreement = [], []
        for token in ids[PREFIX+DECODE:PREFIX+DECODE+3]:
            t = torch.tensor([[token]])
            out = model(input_ids=t, past_key_values=rebuilt, use_cache=True, logits_to_keep=1)
            rebuilt = out.past_key_values
            actual = stream.advance(t)
            after_gaps.append(float((out.logits-actual).abs().max()))
            agreement.append(bool(out.logits.argmax() == actual.argmax()))
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': PREFIX, 'streamed_tokens': DECODE,
            'boundary_layer': BOUNDARY, 'activation_bytes_before_update': (PREFIX+DECODE)*text.config.hidden_size*4,
            'initial_prefill_seconds': {'normal': normal_initial, 'streaming': stream_initial},
            'decode_seconds': times, 'median_decode_seconds': {k: statistics.median(v) for k,v in times.items()},
            'post_update_rebuild_seconds': {'normal_full': full, 'stream_partial': refresh},
            'lifecycle_seconds': {'normal_full': normal_initial + sum(times['normal']) + full,
                                  'stream_partial': stream_initial + sum(times['streaming']) + refresh},
            'timing_scope': 'prefill plus 32 forced decodes plus one post-update rebuild; excludes training, verification, later decode, tokenization and storage',
            'pre_update_max_logit_gap': max_before, 'post_update_max_cache_gap': cache_gap,
            'post_update_logit_gaps': after_gaps, 'post_update_greedy_agreement': agreement,
            'training_loss': float(loss.detach()), 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('qwen35_streaming_partial.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
