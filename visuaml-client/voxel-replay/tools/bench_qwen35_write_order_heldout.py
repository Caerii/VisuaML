"""Prospective prompt check for two previously explored recurrent heads."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

# Chosen before measuring these prompts. Only the first five tokens are used.
PROMPTS = ('Winter winds scattered leaves across the empty square.',
           'Every morning the baker opened a small neighborhood shop.',
           'Ocean currents carry warm water toward northern shores.',
           'A curious child found a marble beneath the staircase.',
           'Several musicians gathered backstage before the concert.',
           'Ancient maps often show coastlines with surprising detail.',
           'Fresh coffee filled the kitchen with a rich aroma.',
           'Yesterday our team reviewed the latest weather report.')
HEADS = ((0, 0), (16, 1))
COMPONENTS = ('recurrent_states', 'conv_states', 'keys', 'values')
FLOOR = .001  # L2 logit difference; avoids unstable ratios near zero.


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    all_ids = [tok(s, return_tensors='pt', add_special_tokens=False).input_ids for s in PROMPTS]
    if any(x.shape[1] < 5 for x in all_ids) or len({tuple(x[0, :5].tolist()) for x in all_ids}) != len(all_ids):
        raise ValueError('each prompt needs a distinct first five-token sequence')

    def decode(forced, cache):
        return model(input_ids=forced, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def head_copy(recipient, donor, index, head):
        cache = deepcopy(recipient)
        cache.layers[index].recurrent_states[:, head].copy_(donor.layers[index].recurrent_states[:, head])
        return cache

    def components_copy(recipient, donor, selected):
        cache = deepcopy(recipient)
        for idx, name in selected:
            getattr(cache.layers[idx], name).copy_(getattr(donor.layers[idx], name))
        return cache

    rows = []
    for text, ids in zip(PROMPTS, all_ids, strict=True):
        prefix, forced = ids[:, :4], ids[:, 4:5]
        base_cache = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        base = decode(forced, base_cache)
        for index, head in HEADS:
            layer = model.model.language_model.layers[index].linear_attn
            original = layer.chunk_gated_delta_rule
            def swapped(q, k, v, **kwargs):
                k, v = k.clone(), v.clone()
                kwargs = dict(kwargs)
                kwargs['g'], kwargs['beta'] = kwargs['g'].clone(), kwargs['beta'].clone()
                for tensor in (k, v, kwargs['g'], kwargs['beta']):
                    tensor[:, [2, 3], head] = tensor[:, [3, 2], head].clone()
                return original(q, k, v, **kwargs)
            try:
                layer.chunk_gated_delta_rule = swapped
                changed = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
            finally:
                layer.chunk_gated_delta_rule = original
            downstream = [(i, name) for i in range(index+1, len(base_cache.layers)) for name in COMPONENTS
                          if getattr(base_cache.layers[i], name, None) is not None]
            all_parts = [(i, name) for i in range(index, len(base_cache.layers)) for name in COMPONENTS
                         if getattr(base_cache.layers[i], name, None) is not None]
            logits = {'full': decode(forced, changed),
                      'state_only': decode(forced, head_copy(base_cache, changed, index, head)),
                      'rescue_state': decode(forced, head_copy(changed, base_cache, index, head)),
                      'restore_downstream': decode(forced, components_copy(changed, base_cache, downstream)),
                      'restore_all': decode(forced, components_copy(changed, base_cache, all_parts)),
                      'sham': decode(forced, head_copy(base_cache, base_cache, index, head))}
            norms = {name: float((value-base).norm()) for name, value in logits.items()}
            nonadd = float((logits['full']-logits['state_only']-logits['rescue_state']+base).norm())
            rows.append({'prompt': text, 'prefix_token_ids': prefix[0].tolist(),
                         'forced_token_id': int(forced[0, 0]), 'layer': index, 'head': head,
                         'l2_logit_gaps': norms, 'above_floor': norms['full'] > FLOOR,
                         'state_only_to_full_ratio': norms['state_only']/norms['full'] if norms['full'] > FLOOR else None,
                         'state_rescue_remaining_ratio': norms['rescue_state']/norms['full'] if norms['full'] > FLOOR else None,
                         'nonadditive_l2': nonadd})
            print(f'Fresh prefix {len(rows)//2 + len(rows)%2}/{len(PROMPTS)}, layer {index}: {norms}', flush=True)
    summary = {}
    for index, head in HEADS:
        subset = [x for x in rows if x['layer'] == index and x['above_floor']]
        summary[str(index)] = {'eligible': len(subset),
                               'median_state_only_ratio': statistics.median(x['state_only_to_full_ratio'] for x in subset) if subset else None,
                               'median_rescue_remaining_ratio': statistics.median(x['state_rescue_remaining_ratio'] for x in subset) if subset else None}
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32 model / float64 comparison',
            'torch': torch.__version__, 'transformers': transformers.__version__, 'prompts': PROMPTS,
            'heads': HEADS, 'full_effect_l2_floor': FLOOR,
            'hypothesis': 'layer 0 head 0 has a lower median state-only/full L2 ratio than layer 16 head 1',
            'summary': summary, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
