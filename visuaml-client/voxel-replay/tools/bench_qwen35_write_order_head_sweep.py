"""Fixed head/layer sweep of write-order cache effects on new text."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

TEXTS = ('At the museum, a conservator carefully examined the painting under a bright lamp. '
         'She noticed a narrow crack near the frame and recorded it in her notebook.',
         'Across the harbor, several fishing boats returned as the morning fog began to lift. '
         'The workers unloaded their catch and prepared the vessels for another journey.',
         'Before the lecture, a student arranged the chairs and checked the microphone. '
         'The professor entered carrying a stack of papers and greeted the waiting audience.')
LAYERS, HEADS, LENGTH, FLOOR = (0, 4, 8, 12, 16, 20), (0, 1, 7, 15), 12, 1e-7


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    ids_list = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TEXTS]
    if any(ids.shape[1] <= LENGTH+1 for ids in ids_list):
        raise ValueError('all texts need a forced token and following token')

    def decode(token, cache):
        return model(input_ids=token, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def patch(recipient, donor, index, head):
        result = deepcopy(recipient)
        result.layers[index].recurrent_states[:, head].copy_(donor.layers[index].recurrent_states[:, head])
        return result

    rows = []
    for text_index, ids in enumerate(ids_list):
        prefix, forced, target = ids[:, :LENGTH], ids[:, LENGTH:LENGTH+1], int(ids[0, LENGTH+1])
        base_cache = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        base = decode(forced, base_cache)
        base_prob, base_logp = base.softmax(-1), base.log_softmax(-1)
        for index in LAYERS:
            layer = model.model.language_model.layers[index].linear_attn
            original = layer.chunk_gated_delta_rule
            for head in HEADS:
                def swapped(q, k, v, **kwargs):
                    k, v = k.clone(), v.clone()
                    kwargs = dict(kwargs)
                    kwargs['g'], kwargs['beta'] = kwargs['g'].clone(), kwargs['beta'].clone()
                    for tensor in (k, v, kwargs['g'], kwargs['beta']):
                        tensor[:, [LENGTH-2, LENGTH-1], head] = tensor[:, [LENGTH-1, LENGTH-2], head].clone()
                    return original(q, k, v, **kwargs)
                try:
                    layer.chunk_gated_delta_rule = swapped
                    changed = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                finally:
                    layer.chunk_gated_delta_rule = original
                values = {'full': decode(forced, changed),
                          'state_only': decode(forced, patch(base_cache, changed, index, head)),
                          'rescue': decode(forced, patch(changed, base_cache, index, head)),
                          'sham': decode(forced, patch(base_cache, base_cache, index, head))}
                stats = {}
                for name, logits in values.items():
                    delta = logits-base
                    tv = float((logits.softmax(-1)-base_prob).abs().sum()/2)
                    stats[name] = {'tv': tv, 'centered_l2': float((delta-delta.mean()).norm()),
                                   'actual_next_logprob_change': float(logits.log_softmax(-1)[target]-base_logp[target]),
                                   'top1_changed': bool(logits.argmax()!=base.argmax())}
                tv = stats['full']['tv']
                rows.append({'text_index': text_index, 'layer': index, 'head': head,
                             'prefix_token_ids': prefix[0].tolist(), 'forced_token_id': int(forced[0, 0]),
                             'actual_next_token_id': target, 'metrics': stats,
                             'state_only_tv_ratio': stats['state_only']['tv']/tv if tv > FLOOR else None,
                             'rescue_tv_ratio': stats['rescue']['tv']/tv if tv > FLOOR else None})
            print(f'Head sweep text {text_index+1}/{len(TEXTS)}, layer {index} complete', flush=True)
    summary = {}
    for index in LAYERS:
        eligible = [r for r in rows if r['layer']==index and r['state_only_tv_ratio'] is not None]
        summary[str(index)] = {'eligible': len(eligible),
            'median_state_ratio': statistics.median(r['state_only_tv_ratio'] for r in eligible) if eligible else None,
            'median_rescue_ratio': statistics.median(r['rescue_tv_ratio'] for r in eligible) if eligible else None}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 metrics', 'texts': TEXTS, 'prefix_length': LENGTH,
            'layers': LAYERS, 'heads': HEADS, 'tv_floor': FLOOR,
            'hypothesis': 'median state-only/full TV ratio across layers 0,4,8 is lower than across layers 12,16,20',
            'summary': summary, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
