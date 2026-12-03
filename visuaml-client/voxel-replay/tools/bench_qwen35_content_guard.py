"""Measure content-checked partial replay and probe a version-counter bypass."""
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
from qwen35_content_guard import ContentCheckedPrefill
from qwen35_partial_cache import PartialPrefill

LENGTH, BOUNDARY, UPDATES, LR = 64, 20, 2, .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    ids_all = tok(TEXT, add_special_tokens=False).input_ids
    ids, token = torch.tensor([ids_all[:LENGTH]]), torch.tensor([[ids_all[LENGTH]]])
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    parameter.requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
    def full():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    def logit(cache):
        return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1).logits.float()
    def cache_gap(a, b):
        maximum = 0.
        for left, right in zip(a.layers, b.layers):
            for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(left, field, None), getattr(right, field, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache shape mismatch: {field}')
                maximum = max(maximum, float((x-y).abs().max()))
        return maximum
    with torch.no_grad():
        full()  # Warm the model before timing.
        start = time.perf_counter(); full(); plain_prefill = time.perf_counter() - start
        start = time.perf_counter(); snapshot = PartialPrefill.capture(model, ids, BOUNDARY); capture = time.perf_counter() - start
        start = time.perf_counter(); guarded = ContentCheckedPrefill(snapshot); initial_digest = time.perf_counter() - start
        snapshot.rebuild()  # Warm layer replay and allocations.
    rows = []
    for n in range(UPDATES):
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            times, caches = {}, {}
            order = ('version', 'content', 'full') if n % 2 == 0 else ('full', 'content', 'version')
            for name in order:
                start = time.perf_counter()
                caches[name] = snapshot.rebuild() if name == 'version' else guarded.rebuild() if name == 'content' else full()
                times[name] = time.perf_counter() - start
            vgap, cgap = cache_gap(caches['version'], caches['full']), cache_gap(caches['content'], caches['full'])
            a, b = logit(deepcopy(caches['content'])), logit(deepcopy(caches['full']))
            rows.append({'update': n+1, 'seconds': times, 'version_cache_gap': vgap, 'content_cache_gap': cgap,
                         'content_next_logit_gap': float((a-b).abs().max()), 'greedy_agrees': bool(a.argmax() == b.argmax()),
                         'training_loss': float(loss.detach())})
        print(f'Content guard cost update {n+1}/{UPDATES}', flush=True)
    upstream = text.layers[0].linear_attn.in_proj_qkv.weight
    version_before = upstream._version
    # This intentionally demonstrates a documented PyTorch version-counter bypass.
    upstream.data.add_(.0001)
    version_unchanged = upstream._version == version_before
    with torch.no_grad():
        incorrectly_reused = snapshot.rebuild()
        rebuilt = full()
        bypass_gap = cache_gap(incorrectly_reused, rebuilt)
        stale_logits, fresh_logits = logit(incorrectly_reused), logit(rebuilt)
    rejected = False
    try:
        guarded.rebuild()
    except RuntimeError as exc:
        rejected = 'recapture required' in str(exc)
    if not version_unchanged or not rejected:
        raise AssertionError('Expected version bypass and content rejection')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': LENGTH, 'boundary_layer': BOUNDARY,
            'updates': UPDATES, 'activation_bytes': snapshot.activation_bytes, 'checked_bytes': guarded.checked_bytes,
            'initial_plain_prefill_seconds': plain_prefill, 'capture_prefill_seconds': capture,
            'initial_digest_seconds': initial_digest,
            'full_total_seconds': plain_prefill + sum(x['seconds']['full'] for x in rows),
            'version_total_seconds': capture + sum(x['seconds']['version'] for x in rows),
            'content_total_seconds': capture + initial_digest + sum(x['seconds']['content'] for x in rows),
            'data_mutation_kept_version': version_unchanged, 'content_guard_rejected': rejected,
            'bypassed_max_cache_gap': bypass_gap,
            'bypassed_next_logit_gap': float((stale_logits-fresh_logits).abs().max()),
            'bypassed_greedy_agrees': bool(stale_logits.argmax() == fresh_logits.argmax()),
            'timing_scope': 'initial prefill and two rebuilds, excluding training, validation, decode and storage',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'content_guard_sha256': sha256(Path(__file__).with_name('qwen35_content_guard.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
