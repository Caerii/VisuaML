"""Measure populated-cache conversion versus prompt rebuild on CPU."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

LENGTHS, REPEATS = (16, 64, 128), 3
TEXT = ('The archive code is red moon. The delivery note is filed beside the ledger. ' * 48)


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    layer = model.model.language_model.layers[0].linear_attn
    width, heads = layer.head_k_dim, layer.num_k_heads
    if heads != layer.num_v_heads:
        raise ValueError('This check assumes equal key and value head counts')
    kd, vd = layer.key_dim, layer.value_dim
    perm = torch.arange(width - 1, -1, -1)
    hp = (torch.arange(heads)[:, None] * width + perm).flatten()
    indices = torch.cat((hp, kd + hp, torch.arange(2*kd, 2*kd + vd)))
    original_qkv, original_conv = layer.in_proj_qkv.weight.clone(), layer.conv1d.weight.clone()
    def configure(rewritten):
        layer.in_proj_qkv.weight.copy_(original_qkv[indices] if rewritten else original_qkv)
        layer.conv1d.weight.copy_(original_conv[indices] if rewritten else original_conv)
    def prefill(ids):
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    def migrate(original):
        result = deepcopy(original)
        result.layers[0].recurrent_states = result.layers[0].recurrent_states[:, :, perm, :].clone()
        result.layers[0].conv_states = result.layers[0].conv_states[:, indices, :].clone()
        return result
    def decode(cache, token):
        return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1).logits.float()
    all_ids = tok(TEXT, add_special_tokens=False).input_ids
    if len(all_ids) <= max(LENGTHS):
        raise ValueError('Text must supply the requested prefix and continuation')
    rows = []
    for length in LENGTHS:
        ids = torch.tensor([all_ids[:length]])
        token = torch.tensor([[all_ids[length]]])
        configure(False)
        old_cache = prefill(ids)
        native_logits = decode(deepcopy(old_cache), token)
        configure(True)
        # Warm both paths before measuring; each timed migration includes a
        # complete cache copy, and each rebuild includes the whole prefill.
        migrate(old_cache)
        prefill(ids)
        times = {'migration': [], 'rebuild': []}
        for repetition in range(REPEATS):
            order = ('migration', 'rebuild') if repetition % 2 == 0 else ('rebuild', 'migration')
            for arm in order:
                start = time.perf_counter()
                cache = migrate(old_cache) if arm == 'migration' else prefill(ids)
                times[arm].append(time.perf_counter() - start)
                del cache
        migrated_logits = decode(migrate(old_cache), token)
        rebuilt_logits = decode(prefill(ids), token)
        rows.append({'prefix_tokens': length, 'seconds': times,
                     'median_seconds': {arm: statistics.median(samples) for arm, samples in times.items()},
                     'migrated_vs_native_logit_max_abs': float((migrated_logits-native_logits).abs().max()),
                     'rebuilt_vs_native_logit_max_abs': float((rebuilt_logits-native_logits).abs().max()),
                     'migrated_vs_rebuilt_logit_max_abs': float((migrated_logits-rebuilt_logits).abs().max()),
                     'greedy_tokens_agree': bool(migrated_logits.argmax() == rebuilt_logits.argmax() == native_logits.argmax())})
        print(f'Measured cache migration at {length} tokens', flush=True)
    configure(False)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'platform': platform.platform(), 'threads': 4,
            'repeats': REPEATS, 'order': 'alternating, both paths warmed',
            'timing_scope': 'full cache copy and two tensor permutations versus full prefill; excludes model rewrite, initial cache creation, and decode',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
