"""Compare immediate and deferred activation concatenation during decoding."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_cache_migration_cost import TEXT
from qwen35_buffered_stream import BufferedOwnedStreaming
from qwen35_owned_stream import OwnedStreamingPartialPrefill

PREFIX, DECODE, BOUNDARY, LR = 64, 64, 20, .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    ids = tok(TEXT, add_special_tokens=False).input_ids
    initial, extended = torch.tensor([ids[:PREFIX]]), torch.tensor([ids[:PREFIX+DECODE]])
    def prefill(tokens):
        return model(input_ids=tokens, use_cache=True, logits_to_keep=1).past_key_values
    with torch.no_grad():
        prefill(initial)
        streams, initial_times = {}, {}
        for name, cls in (('immediate', OwnedStreamingPartialPrefill), ('buffered', BufferedOwnedStreaming)):
            start = time.perf_counter(); streams[name] = cls.capture(model, initial, BOUNDARY); initial_times[name] = time.perf_counter()-start
        times = {name: [] for name in streams}
        pre_gap = 0.
        for i, token in enumerate(ids[PREFIX:PREFIX+DECODE]):
            outputs, t = {}, torch.tensor([[token]])
            for name in (('immediate', 'buffered') if i % 2 == 0 else ('buffered', 'immediate')):
                start = time.perf_counter(); outputs[name] = streams[name].advance(t); times[name].append(time.perf_counter()-start)
            pre_gap = max(pre_gap, float((outputs['immediate']-outputs['buffered']).abs().max()))
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    parameter.requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
    loss = model(input_ids=initial, labels=initial, use_cache=False).loss
    loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        activation_bytes = {name: stream.activation_bytes for name, stream in streams.items()}
        retained_tokens = {name: stream.token_count for name, stream in streams.items()}
        refresh = {}
        for name, stream in streams.items():
            start = time.perf_counter(); stream.refresh(); refresh[name] = time.perf_counter()-start
        start = time.perf_counter(); rebuilt = prefill(extended); full = time.perf_counter()-start
        cache_gaps = {}
        for name, stream in streams.items():
            cache = stream.cache_copy()
            gaps = []
            for left, right in zip(cache.layers, rebuilt.layers):
                for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                    a, b = getattr(left, field, None), getattr(right, field, None)
                    if a is None and b is None:
                        continue
                    if a is None or b is None or a.shape != b.shape:
                        raise ValueError(f'cache mismatch: {field}')
                    gaps.append(float((a-b).abs().max()))
            cache_gaps[name] = max(gaps)
        post_gaps, greedy = {name: [] for name in streams}, {name: [] for name in streams}
        for token in ids[PREFIX+DECODE:PREFIX+DECODE+3]:
            t = torch.tensor([[token]])
            out = model(input_ids=t, past_key_values=rebuilt, use_cache=True, logits_to_keep=1)
            rebuilt = out.past_key_values
            for name, stream in streams.items():
                other = stream.advance(t)
                post_gaps[name].append(float((out.logits-other).abs().max()))
                greedy[name].append(bool(out.logits.argmax() == other.argmax()))
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': PREFIX, 'decode_tokens': DECODE,
            'boundary_layer': BOUNDARY, 'initial_prefill_seconds': initial_times, 'decode_seconds': times,
            'median_decode_seconds': {name: statistics.median(values) for name, values in times.items()},
            'refresh_seconds': refresh, 'full_prefill_seconds': full,
            'lifecycle_seconds': {name: initial_times[name]+sum(times[name])+refresh[name] for name in streams},
            'timing_scope': 'one initial prefill, 64 forced decodes and one post-update refresh; excludes training, validation, later decode, tokenization and storage',
            'activation_tensor_bytes': activation_bytes, 'retained_tokens': retained_tokens,
            'pre_update_max_logit_gap': pre_gap, 'post_update_max_cache_gaps': cache_gaps,
            'post_update_logit_gaps': post_gaps, 'post_update_greedy_agreement': greedy,
            'training_loss': float(loss.detach()), 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'buffer_helper_sha256': sha256(Path(__file__).with_name('qwen35_buffered_stream.py').read_bytes()).hexdigest(),
            'owned_helper_sha256': sha256(Path(__file__).with_name('qwen35_owned_stream.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
