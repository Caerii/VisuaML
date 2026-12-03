"""Check continued decoding and partial refresh after a late-layer update."""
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
from qwen35_streaming_partial import StreamingPartialPrefill

LENGTH, BOUNDARY, LR = 64, 20, .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    all_ids = tok(TEXT, add_special_tokens=False).input_ids
    prefix = torch.tensor([all_ids[:LENGTH]])
    before, after = all_ids[LENGTH:LENGTH+3], all_ids[LENGTH+3:LENGTH+6]
    with torch.no_grad():
        original = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        start = time.perf_counter(); stream = StreamingPartialPrefill.capture(model, prefix, BOUNDARY); capture = time.perf_counter()-start
        pre_gaps = []
        for token in before:
            t = torch.tensor([[token]])
            standard = model(input_ids=t, past_key_values=original, use_cache=True, logits_to_keep=1)
            original = standard.past_key_values
            streamed = stream.advance(t)
            pre_gaps.append(float((standard.logits-streamed).abs().max()))
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    for p in model.parameters():
        p.requires_grad_(False)
    parameter.requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
    loss = model(input_ids=prefix, labels=prefix, use_cache=False).loss
    loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    stale_rejected = False
    try:
        stream.advance(torch.tensor([[after[0]]]))
    except RuntimeError as exc:
        stale_rejected = 'refresh or recapture' in str(exc)
    if not stale_rejected:
        raise AssertionError('Advance accepted stale downstream cache')
    full_ids = torch.tensor([all_ids[:LENGTH+len(before)]])
    with torch.no_grad():
        start = time.perf_counter(); stream.refresh(); refresh = time.perf_counter()-start
        start = time.perf_counter(); fresh = model(input_ids=full_ids, use_cache=True, logits_to_keep=1).past_key_values; full = time.perf_counter()-start
        streamed_cache = stream.cache_copy()
        cache_gaps = []
        for left, right in zip(streamed_cache.layers, fresh.layers):
            for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(left, field, None), getattr(right, field, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache shape mismatch: {field}')
                cache_gaps.append(float((x-y).abs().max()))
        post_gaps, token_agreements = [], []
        for token in after:
            t = torch.tensor([[token]])
            standard = model(input_ids=t, past_key_values=fresh, use_cache=True, logits_to_keep=1)
            fresh = standard.past_key_values
            streamed = stream.advance(t)
            post_gaps.append(float((standard.logits-streamed).abs().max()))
            token_agreements.append(bool(standard.logits.argmax() == streamed.argmax()))
    with torch.no_grad():
        text.layers[0].linear_attn.in_proj_qkv.weight.add_(0.)
    upstream_rejected = False
    try:
        stream.refresh()
    except RuntimeError as exc:
        upstream_rejected = 'recapture required' in str(exc)
    if not upstream_rejected:
        raise AssertionError('Refresh accepted changed upstream parameter')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'initial_tokens': LENGTH, 'before_update_tokens': len(before),
            'after_update_tokens': len(after), 'retained_tokens_final': stream.token_count,
            'activation_bytes_final': stream.activation_bytes, 'boundary_layer': BOUNDARY,
            'stale_advance_rejected': stale_rejected, 'upstream_change_rejected': upstream_rejected,
            'pre_update_logit_gaps': pre_gaps, 'post_refresh_max_cache_gap': max(cache_gaps),
            'post_update_logit_gaps': post_gaps, 'post_update_greedy_agreement': token_agreements,
            'capture_seconds': capture, 'partial_refresh_seconds': refresh, 'full_prefill_seconds': full,
            'timing_scope': 'one capture and one refresh/full prefill; excludes training, decoding, validation and storage',
            'training_loss': float(loss.detach()), 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'stream_helper_sha256': sha256(Path(__file__).with_name('qwen35_streaming_partial.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
