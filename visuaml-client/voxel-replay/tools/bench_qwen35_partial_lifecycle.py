"""Measure a guarded retained-activation cache across repeated weight updates."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_cache_migration_cost import TEXT
from qwen35_partial_cache import PartialPrefill

LENGTH, BOUNDARY, UPDATES, LR = 64, 20, 3, .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    all_ids = tok(TEXT, add_special_tokens=False).input_ids
    ids, suffix = torch.tensor([all_ids[:LENGTH]]), all_ids[LENGTH:LENGTH+3]
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    parameter.requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
    def full():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    def compare(a, b):
        gaps = []
        for i, (left, right) in enumerate(zip(a.layers, b.layers)):
            for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(left, field, None), getattr(right, field, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache mismatch {i}:{field}')
                gaps.append(float((x-y).abs().max()))
        return max(gaps)
    def decode(cache):
        results = []
        for token in suffix:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            results.append(out.logits.float())
        return results
    with torch.no_grad():
        full()  # Warm up the ordinary prefill path.
        start = time.perf_counter(); full(); plain_prefill = time.perf_counter() - start
        start = time.perf_counter(); snapshot = PartialPrefill.capture(model, ids, BOUNDARY); capture_prefill = time.perf_counter() - start
        snapshot.rebuild()  # Warm the partial replay path.
    rows = []
    for n in range(UPDATES):
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            result, times = {}, {}
            order = ('partial', 'full') if n % 2 == 0 else ('full', 'partial')
            for arm in order:
                start = time.perf_counter()
                result[arm] = snapshot.rebuild() if arm == 'partial' else full()
                times[arm] = time.perf_counter() - start
            cache_gap = compare(result['partial'], result['full'])
            a, b = decode(deepcopy(result['partial'])), decode(deepcopy(result['full']))
            rows.append({'update': n + 1, 'training_loss': float(loss.detach()), 'seconds': times,
                         'max_cache_abs_gap': cache_gap,
                         'max_decode_logit_gap': max(float((x-y).abs().max()) for x,y in zip(a,b)),
                         'all_greedy_tokens_agree': all(x.argmax() == y.argmax() for x,y in zip(a,b))})
        print(f'Partial cache lifecycle update {n+1}/{UPDATES}', flush=True)
    model.train()
    mode_rejected = False
    try:
        snapshot.rebuild()
    except RuntimeError as exc:
        mode_rejected = 'recapture required' in str(exc)
    finally:
        model.eval()
    if not mode_rejected:
        raise AssertionError('Training mode was not rejected')
    # An upstream in-place version change must make reuse fail closed.
    with torch.no_grad():
        text.layers[0].linear_attn.in_proj_qkv.weight.add_(0.)
    rejected = False
    try:
        snapshot.rebuild()
    except RuntimeError as exc:
        rejected = 'recapture required' in str(exc)
    if not rejected:
        raise AssertionError('Upstream mutation was not rejected')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': LENGTH, 'boundary_layer': BOUNDARY,
            'updates': UPDATES, 'learning_rate': LR, 'activation_bytes': snapshot.activation_bytes,
            'initial_plain_prefill_seconds': plain_prefill, 'initial_capture_prefill_seconds': capture_prefill,
            'partial_lifecycle_seconds': capture_prefill + sum(row['seconds']['partial'] for row in rows),
            'full_lifecycle_seconds': plain_prefill + sum(row['seconds']['full'] for row in rows),
            'timing_scope': 'initial prefill plus three rebuilds; excludes training, validation, decode, tokenization and storage',
            'upstream_mutation_rejected': rejected, 'training_mode_rejected': mode_rejected, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('qwen35_partial_cache.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
