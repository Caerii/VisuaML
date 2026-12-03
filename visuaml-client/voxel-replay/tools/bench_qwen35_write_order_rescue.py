"""Separate recurrent-state and other-cache effects after a write-order intervention."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_decayed_write_order import LAYERS, PROMPTS
from bench_qwen35_write_order_causal import HEADS


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    rows = []

    def replace_one(recipient, donor, layer, head):
        cache = deepcopy(recipient)
        cache.layers[layer].recurrent_states[:, head].copy_(donor.layers[layer].recurrent_states[:, head])
        return cache

    def continuation(ids, cache):
        return model(input_ids=ids, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def difference(base, changed):
        diff = changed-base
        return {'max_abs_logit': float(diff.abs().max()), 'mean_abs_logit': float(diff.abs().mean()),
                'kl': float((base.softmax(-1)*(base.log_softmax(-1)-changed.log_softmax(-1))).sum()),
                'top1': int(changed.argmax())}

    for text in PROMPTS:
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < 6:
            raise ValueError('requires at least six tokens')
        prefix, forced, actual_next = ids[:, :4], ids[:, 4:5], int(ids[0, 5])
        baseline = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        native_logits = continuation(forced, baseline)
        for index in LAYERS:
            layer = model.model.language_model.layers[index].linear_attn
            original = layer.chunk_gated_delta_rule
            try:
                for head in HEADS:
                    def swapped(q, k, v, **kwargs):
                        k, v = k.clone(), v.clone()
                        kwargs = dict(kwargs)
                        kwargs['g'], kwargs['beta'] = kwargs['g'].clone(), kwargs['beta'].clone()
                        for t in (k, v, kwargs['g'], kwargs['beta']):
                            t[:, [2, 3], head] = t[:, [3, 2], head].clone()
                        return original(q, k, v, **kwargs)
                    layer.chunk_gated_delta_rule = swapped
                    changed = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                    # Decode uses the normal single-token recurrent kernel. Restore
                    # the chunk function too, so the continuation path is explicit.
                    layer.chunk_gated_delta_rule = original
                    caches = {'full': changed,
                              'state_only': replace_one(baseline, changed, index, head),
                              'rescue': replace_one(changed, baseline, index, head),
                              'sham': replace_one(baseline, baseline, index, head)}
                    logits = {name: continuation(forced, cache) for name, cache in caches.items()}
                    interactions = logits['full'] - logits['state_only'] - logits['rescue'] + native_logits
                    row = {'text': text, 'layer': index, 'head': head,
                           'prefix_token_ids': prefix[0].tolist(), 'forced_token_id': int(forced[0, 0]),
                           'actual_next_token_id': actual_next, 'baseline_top1': int(native_logits.argmax()),
                           'baseline_actual_next_log_probability': float(native_logits.log_softmax(-1)[actual_next]),
                           'arms': {name: {**difference(native_logits, value),
                                           'actual_next_log_probability_delta': float(value.log_softmax(-1)[actual_next] - native_logits.log_softmax(-1)[actual_next])}
                                    for name, value in logits.items()},
                           'nonadditivity_max_abs_logit': float(interactions.abs().max())}
                    rows.append(row)
                    print(f'Rescue layer {index} head {head}: full={row["arms"]["full"]["max_abs_logit"]:.6g} '
                          f'state={row["arms"]["state_only"]["max_abs_logit"]:.6g} '
                          f'rescue={row["arms"]["rescue"]["max_abs_logit"]:.6g}', flush=True)
            finally:
                layer.chunk_gated_delta_rule = original
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 comparisons', 'layers': LAYERS, 'heads': HEADS,
            'prompts': PROMPTS, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('bench_qwen35_decayed_write_order.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
