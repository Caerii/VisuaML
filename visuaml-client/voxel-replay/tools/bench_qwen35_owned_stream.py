"""Compare owned-cache, copied-cache, and ordinary streaming on Qwen3.5."""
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
from qwen35_owned_stream import OwnedStreamingPartialPrefill
from qwen35_streaming_partial import StreamingPartialPrefill

PREFIX, DECODE, BOUNDARY, LR = 64, 32, 20, .0001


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
    arms = ('normal', 'copying', 'owned')
    with torch.no_grad():
        prefill(initial)
        initial_times = {}
        start = time.perf_counter(); normal_cache = prefill(initial); initial_times['normal'] = time.perf_counter()-start
        start = time.perf_counter(); copying = StreamingPartialPrefill.capture(model, initial, BOUNDARY); initial_times['copying'] = time.perf_counter()-start
        start = time.perf_counter(); owned = OwnedStreamingPartialPrefill.capture(model, initial, BOUNDARY); initial_times['owned'] = time.perf_counter()-start
        times = {name: [] for name in arms}
        gaps = {'copying': 0., 'owned': 0.}
        for i, token in enumerate(ids[PREFIX:PREFIX+DECODE]):
            t, outputs = torch.tensor([[token]]), {}
            order = arms[i % len(arms):] + arms[:i % len(arms)]
            for name in order:
                start = time.perf_counter()
                if name == 'normal':
                    out = model(input_ids=t, past_key_values=normal_cache, use_cache=True, logits_to_keep=1)
                    normal_cache, outputs[name] = out.past_key_values, out.logits
                else:
                    outputs[name] = (copying if name == 'copying' else owned).advance(t)
                times[name].append(time.perf_counter()-start)
            for name in gaps:
                gaps[name] = max(gaps[name], float((outputs['normal']-outputs[name]).abs().max()))
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    parameter.requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
    loss = model(input_ids=initial, labels=initial, use_cache=False).loss
    loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        start = time.perf_counter(); copying.refresh(); copying_refresh = time.perf_counter()-start
        start = time.perf_counter(); owned.refresh(); owned_refresh = time.perf_counter()-start
        start = time.perf_counter(); rebuilt = prefill(extended); full_refresh = time.perf_counter()-start
        caches = {'copying': copying.cache_copy(), 'owned': owned.cache_copy()}
        cache_gaps = {}
        for name, cache in caches.items():
            values = []
            for left, right in zip(cache.layers, rebuilt.layers):
                for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                    x, y = getattr(left, field, None), getattr(right, field, None)
                    if x is None and y is None:
                        continue
                    if x is None or y is None or x.shape != y.shape:
                        raise ValueError(f'cache mismatch: {field}')
                    values.append(float((x-y).abs().max()))
            cache_gaps[name] = max(values)
        post_gaps, greedy = {'copying': [], 'owned': []}, {'copying': [], 'owned': []}
        for token in ids[PREFIX+DECODE:PREFIX+DECODE+3]:
            t = torch.tensor([[token]])
            out = model(input_ids=t, past_key_values=rebuilt, use_cache=True, logits_to_keep=1)
            rebuilt = out.past_key_values
            for name, stream in (('copying', copying), ('owned', owned)):
                other = stream.advance(t)
                post_gaps[name].append(float((out.logits-other).abs().max()))
                greedy[name].append(bool(out.logits.argmax() == other.argmax()))
    refresh = {'normal': full_refresh, 'copying': copying_refresh, 'owned': owned_refresh}
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': PREFIX, 'decode_tokens': DECODE,
            'boundary_layer': BOUNDARY, 'initial_prefill_seconds': initial_times, 'decode_seconds': times,
            'median_decode_seconds': {name: statistics.median(values) for name, values in times.items()},
            'refresh_seconds': refresh,
            'lifecycle_seconds': {name: initial_times[name]+sum(times[name])+refresh[name] for name in arms},
            'timing_scope': 'one initial prefill, 32 forced decodes, one post-update refresh; excludes training, validation, later decode, tokenization, storage',
            'pre_update_max_logit_gaps': gaps, 'post_update_max_cache_gaps': cache_gaps,
            'post_update_logit_gaps': post_gaps, 'post_update_greedy_agreement': greedy,
            'activation_bytes_at_update': (PREFIX+DECODE)*text.config.hidden_size*4,
            'training_loss': float(loss.detach()), 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'owned_helper_sha256': sha256(Path(__file__).with_name('qwen35_owned_stream.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
