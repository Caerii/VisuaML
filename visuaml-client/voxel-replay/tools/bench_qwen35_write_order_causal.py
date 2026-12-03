"""Swap two fixed recurrent writes inside Qwen and measure downstream logits."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_decayed_write_order import LAYERS, PROMPTS, predicted

HEADS = (0, 1)


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    rows = []

    def score(a, b):
        # Accumulate KL in float64: small float32 differences can otherwise
        # produce a spurious negative divergence through rounding.
        a, b = a.double(), b.double()
        return {'max_logit_gap': float((a-b).abs().max()),
                'mean_abs_logit_gap': float((a-b).abs().mean()),
                'top1_before': int(a.argmax()), 'top1_after': int(b.argmax()),
                'kl_before_to_after': float((a.softmax(-1)*(a.log_softmax(-1)-b.log_softmax(-1))).sum())}

    for text in PROMPTS:
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < 5:
            raise ValueError('requires at least five tokens')
        prefix, continuation = ids[:, :4], ids[:, 4:5]
        for index in LAYERS:
            layer = model.model.language_model.layers[index].linear_attn
            native_kernel = layer.chunk_gated_delta_rule
            capture = {}
            def native(q, k, v, **kwargs):
                capture['values'] = tuple(t.detach().double().clone() for t in (k, v, kwargs['g'], kwargs['beta']))
                return native_kernel(q, k, v, **kwargs)
            try:
                layer.chunk_gated_delta_rule = native
                prestate = model(input_ids=prefix[:, :2], use_cache=True).past_key_values.layers[index].recurrent_states.clone()
                baseline = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
                keys, values, g, beta = capture['values']
                keys = keys / (keys.square().sum(dim=-1, keepdim=True)+1e-6).sqrt()
                baseline_state = baseline.past_key_values.layers[index].recurrent_states.clone()
                continued = model(input_ids=continuation, past_key_values=deepcopy(baseline.past_key_values),
                                  use_cache=True, logits_to_keep=1)
                for head in HEADS:
                    def swapped(q, k, v, **kwargs):
                        k, v = k.clone(), v.clone()
                        kwargs = dict(kwargs)
                        kwargs['g'], kwargs['beta'] = kwargs['g'].clone(), kwargs['beta'].clone()
                        for t in (k, v, kwargs['g'], kwargs['beta']):
                            t[:, [2, 3], head] = t[:, [3, 2], head].clone()
                        return native_kernel(q, k, v, **kwargs)
                    layer.chunk_gated_delta_rule = swapped
                    changed = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
                    changed_state = changed.past_key_values.layers[index].recurrent_states
                    # Native A->B minus intervened B->A; all operands are captured from native.
                    a, b = keys[0, 2, head], keys[0, 3, head]
                    x, y = values[0, 2, head], values[0, 3, head]
                    expected = predicted(prestate[0, head].double(), a, b, x, y,
                                         beta[0, 2, head], beta[0, 3, head],
                                         g[0, 2, head].exp(), g[0, 3, head].exp())
                    actual = baseline_state[0, head].double() - changed_state[0, head].double()
                    # The following token uses the ordinary single-token kernel and the changed cache.
                    post = model(input_ids=continuation, past_key_values=deepcopy(changed.past_key_values),
                                 use_cache=True, logits_to_keep=1)
                    row = {'text': text, 'prefix_token_ids': prefix[0].tolist(),
                           'forced_token_id': int(continuation[0, 0]), 'layer': index, 'head': head,
                           'predicted_state_change_norm': float(expected.norm()),
                           'state_prediction_max_error': float((expected-actual).abs().max()),
                           'at_end_of_prefix': score(baseline.logits[0, -1], changed.logits[0, -1]),
                           'after_forced_token': score(continued.logits[0, -1], post.logits[0, -1])}
                    rows.append(row)
                    print(f'Write intervention layer {index}, head {head}: {row["after_forced_token"]}', flush=True)
            finally:
                layer.chunk_gated_delta_rule = native_kernel
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 prediction', 'positions': [2, 3],
            'layers': LAYERS, 'heads': HEADS, 'prompts': PROMPTS,
            'intervention': 'swap captured key, value, decay and beta at two positions in one head; leave queries unchanged',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('bench_qwen35_decayed_write_order.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
