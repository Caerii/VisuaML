"""Test cache contribution on fresh prefixes at multiple context lengths."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

# Fixed in advance; all texts have at least 25 tokens under this checkpoint.
TEXTS = (
    'When the mountain guide reached the wooden bridge, she paused to inspect the river below. '
    'Clouds gathered over the valley while the rest of the group unpacked their raincoats and checked the map.',
    'Inside the city library, a volunteer sorted donated books by subject and date. '
    'One old volume contained a folded letter, and the librarian carefully placed it beside the catalog for later review.',
    'A marine biologist observed the reef from a small research vessel. '
    'The crew recorded water temperature, wind direction, and the movement of several fish before returning to shore.',
    'During the rehearsal, the pianist stopped to adjust the tempo of the final passage. '
    'The conductor listened closely and asked the musicians to try the phrase again with a softer ending.',
)
LENGTHS = (4, 12, 24)
HEADS = ((0, 0), (16, 1))
PARTS = ('recurrent_states', 'conv_states', 'keys', 'values')
FLOOR = .001


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    inputs = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TEXTS]
    if any(ids.shape[1] <= max(LENGTHS) for ids in inputs):
        raise ValueError('all texts must contain the largest prefix plus a continuation token')

    def decode(token, cache):
        return model(input_ids=token, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def head_copy(recipient, donor, index, head):
        out = deepcopy(recipient)
        out.layers[index].recurrent_states[:, head].copy_(donor.layers[index].recurrent_states[:, head])
        return out

    def restore_all(recipient, donor, index):
        out = deepcopy(recipient)
        for i in range(index, len(out.layers)):
            for name in PARTS:
                target = getattr(out.layers[i], name, None)
                if target is not None:
                    target.copy_(getattr(donor.layers[i], name))
        return out

    rows = []
    for text_index, ids in enumerate(inputs):
        for length in LENGTHS:
            prefix, forced = ids[:, :length], ids[:, length:length+1]
            base_cache = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
            baseline = decode(forced, base_cache)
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
                          'restore_all': decode(forced, restore_all(changed, base_cache, index)),
                          'sham': decode(forced, head_copy(base_cache, base_cache, index, head))}
                norms = {name: float((value-baseline).norm()) for name, value in values.items()}
                nonadd = float((values['full']-values['state_only']-values['rescue']+baseline).norm())
                row = {'text_index': text_index, 'prefix_length': length, 'prefix_token_ids': prefix[0].tolist(),
                       'forced_token_id': int(forced[0, 0]), 'layer': index, 'head': head,
                       'l2_logit_gaps': norms, 'eligible': norms['full'] > FLOOR,
                       'state_ratio': norms['state_only']/norms['full'] if norms['full'] > FLOOR else None,
                       'rescue_ratio': norms['rescue']/norms['full'] if norms['full'] > FLOOR else None,
                       'nonadditive_l2': nonadd, 'full_top1_changed': bool(values['full'].argmax()!=baseline.argmax())}
                rows.append(row)
                print(f'Text {text_index+1}/{len(TEXTS)}, length {length}, layer {index}: {norms}', flush=True)
    summary = {}
    for length in LENGTHS:
        for index, _ in HEADS:
            selected = [r for r in rows if r['prefix_length']==length and r['layer']==index and r['eligible']]
            summary[f'{length}:{index}'] = {'eligible': len(selected),
                'median_state_ratio': statistics.median(r['state_ratio'] for r in selected) if selected else None,
                'median_rescue_ratio': statistics.median(r['rescue_ratio'] for r in selected) if selected else None}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 comparisons', 'texts': TEXTS,
            'lengths': LENGTHS, 'heads': HEADS, 'floor': FLOOR,
            'hypothesis': 'at each length the median state-only/full ratio is lower for layer 0 head 0 than layer 16 head 1',
            'summary': summary, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
