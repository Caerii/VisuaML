"""Compare target and equal-size downstream cache windows across depth."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

TEXTS = ('On the hillside a gardener planted herbs beside a narrow stone path. '
         'After watering the soil she closed the gate and returned to the house.',
         'At the observatory an astronomer adjusted the telescope before nightfall. '
         'A colleague checked the weather while the computers recorded the first images.',
         'The chef arranged vegetables on a wooden board near the kitchen window. '
         'Soon the guests arrived and everyone sat together around the long table.')
LAYERS, HEADS, LENGTH, WINDOW, FLOOR = (0, 4, 8, 12, 16, 20), (0, 7), 12, 3, 1e-7
PARTS = ('recurrent_states', 'conv_states', 'keys', 'values')


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()

    def decode(token, cache):
        return model(input_ids=token, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def patch(recipient, donor, index, head, selected, include_head=False):
        out = deepcopy(recipient)
        if include_head:
            out.layers[index].recurrent_states[:, head].copy_(donor.layers[index].recurrent_states[:, head])
        for layer, name in selected:
            getattr(out.layers[layer], name).copy_(getattr(donor.layers[layer], name))
        return out

    rows = []
    for text_index, text in enumerate(TEXTS):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] <= LENGTH:
            raise ValueError('text must contain the prefix and a continuation token')
        prefix, forced = ids[:, :LENGTH], ids[:, LENGTH:LENGTH+1]
        base_cache = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        base = decode(forced, base_cache)
        base_prob = base.softmax(-1)
        for index in LAYERS:
            if index+WINDOW >= len(base_cache.layers):
                raise ValueError('incomplete downstream window')
            nearby = [(i, name) for i in range(index+1, index+WINDOW+1) for name in PARTS
                      if getattr(base_cache.layers[i], name, None) is not None]
            downstream = [(i, name) for i in range(index+1, len(base_cache.layers)) for name in PARTS
                          if getattr(base_cache.layers[i], name, None) is not None]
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
                caches = {'full': changed,
                          'head_only': patch(base_cache, changed, index, head, [], True),
                          'window_only': patch(base_cache, changed, index, head, nearby),
                          'head_and_window': patch(base_cache, changed, index, head, nearby, True),
                          'all_downstream': patch(base_cache, changed, index, head, downstream),
                          'sham': patch(base_cache, base_cache, index, head, [], True)}
                tv = {name: float((decode(forced, cache).softmax(-1)-base_prob).abs().sum()/2)
                      for name, cache in caches.items()}
                rows.append({'text_index': text_index, 'layer': index, 'head': head,
                             'prefix_token_ids': prefix[0].tolist(), 'forced_token_id': int(forced[0, 0]),
                             'window_components': [[i, name] for i, name in nearby], 'tv': tv,
                             'head_to_full': tv['head_only']/tv['full'] if tv['full']>FLOOR else None,
                             'window_to_full': tv['window_only']/tv['full'] if tv['full']>FLOOR else None,
                             'head_to_local_sum': tv['head_only']/(tv['head_only']+tv['window_only'])
                             if tv['head_only']+tv['window_only']>FLOOR else None})
            print(f'Matched-window text {text_index+1}/{len(TEXTS)}, layer {index} complete', flush=True)
    summary = {}
    for index in LAYERS:
        subset = [r for r in rows if r['layer']==index and r['head_to_full'] is not None]
        local = [r['head_to_local_sum'] for r in subset if r['head_to_local_sum'] is not None]
        summary[str(index)] = {'eligible': len(subset),
                               'median_head_to_full': statistics.median(r['head_to_full'] for r in subset) if subset else None,
                               'median_window_to_full': statistics.median(r['window_to_full'] for r in subset) if subset else None,
                               'median_head_to_local_sum': statistics.median(local) if local else None}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 probabilities', 'texts': TEXTS,
            'layers': LAYERS, 'heads': HEADS, 'prefix_length': LENGTH, 'window_length': WINDOW, 'floor': FLOOR,
            'question': 'Does the early versus late difference persist when comparing the target state with three downstream cache layers?',
            'summary': summary, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
