"""Reassess cache interventions using shift-invariant probability metrics."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_write_order_context_lengths import TEXTS, LENGTHS, HEADS

CENTERED_FLOOR, TV_FLOOR = .001, 1e-7


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    inputs = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TEXTS]
    if any(ids.shape[1] <= max(LENGTHS)+1 for ids in inputs):
        raise ValueError('all texts require a target after the forced token')

    def decode(token, cache):
        return model(input_ids=token, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def head_copy(recipient, donor, index, head):
        out = deepcopy(recipient)
        out.layers[index].recurrent_states[:, head].copy_(donor.layers[index].recurrent_states[:, head])
        return out

    rows = []
    for text_index, ids in enumerate(inputs):
        for length in LENGTHS:
            prefix, forced, target = ids[:, :length], ids[:, length:length+1], int(ids[0, length+1])
            base_cache = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
            base = decode(forced, base_cache)
            base_prob, base_logprob = base.softmax(-1), base.log_softmax(-1)
            for index, head in HEADS:
                layer = model.model.language_model.layers[index].linear_attn
                original = layer.chunk_gated_delta_rule
                def swapped(q, k, v, **kwargs):
                    k, v = k.clone(), v.clone()
                    kwargs = dict(kwargs)
                    kwargs['g'], kwargs['beta'] = kwargs['g'].clone(), kwargs['beta'].clone()
                    for tensor in (k, v, kwargs['g'], kwargs['beta']):
                        tensor[:, [length-2, length-1], head] = tensor[:, [length-1, length-2], head].clone()
                    return original(q, k, v, **kwargs)
                try:
                    layer.chunk_gated_delta_rule = swapped
                    changed = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                finally:
                    layer.chunk_gated_delta_rule = original
                values = {'full': decode(forced, changed),
                          'state_only': decode(forced, head_copy(base_cache, changed, index, head)),
                          'rescue': decode(forced, head_copy(changed, base_cache, index, head)),
                          'sham': decode(forced, head_copy(base_cache, base_cache, index, head))}
                metrics = {}
                for name, logits in values.items():
                    diff = logits-base
                    centered = diff-diff.mean()
                    probability = logits.softmax(-1)
                    metrics[name] = {'raw_l2': float(diff.norm()), 'mean_logit_shift': float(diff.mean()),
                                     'centered_l2': float(centered.norm()),
                                     'total_variation': float((probability-base_prob).abs().sum()/2),
                                     'kl': float((base_prob*(base_logprob-logits.log_softmax(-1))).sum()),
                                     'target_log_probability_change': float(logits.log_softmax(-1)[target]-base_logprob[target]),
                                     'top1_changed': bool(logits.argmax()!=base.argmax())}
                full = metrics['full']
                row = {'text_index': text_index, 'length': length, 'layer': index, 'head': head,
                       'prefix_token_ids': prefix[0].tolist(), 'forced_token_id': int(forced[0, 0]),
                       'target_token_id': target, 'metrics': metrics,
                       'centered_ratio': metrics['state_only']['centered_l2']/full['centered_l2'] if full['centered_l2']>CENTERED_FLOOR else None,
                       'tv_ratio': metrics['state_only']['total_variation']/full['total_variation'] if full['total_variation']>TV_FLOOR else None}
                rows.append(row)
                print(f'Probability check text {text_index+1}/{len(TEXTS)}, length {length}, layer {index}: '
                      f'centered={row["centered_ratio"]}, TV={row["tv_ratio"]}', flush=True)
    summary = {}
    for length in LENGTHS:
        for index, _ in HEADS:
            selected = [r for r in rows if r['length']==length and r['layer']==index]
            centered = [r['centered_ratio'] for r in selected if r['centered_ratio'] is not None]
            tv = [r['tv_ratio'] for r in selected if r['tv_ratio'] is not None]
            summary[f'{length}:{index}'] = {'eligible_centered': len(centered),
                'median_centered_ratio': statistics.median(centered) if centered else None,
                'eligible_tv': len(tv), 'median_tv_ratio': statistics.median(tv) if tv else None}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 metric', 'texts': TEXTS, 'lengths': LENGTHS,
            'heads': HEADS, 'centered_floor': CENTERED_FLOOR, 'tv_floor': TV_FLOOR,
            'summary': summary, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'fixture_sha256': sha256(Path(__file__).with_name('bench_qwen35_write_order_context_lengths.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
