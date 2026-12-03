"""Explore which downstream cache components carry write-intervention effects."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_decayed_write_order import PROMPTS

# Exploratory cases selected from the preceding rescue experiment.
CASES = ((PROMPTS[0], 0, 0), (PROMPTS[1], 16, 1))
COMPONENTS = ('recurrent_states', 'conv_states', 'keys', 'values')


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    rows = []

    def decode(ids, cache):
        return model(input_ids=ids, past_key_values=deepcopy(cache), use_cache=True,
                     logits_to_keep=1).logits[0, -1].double()

    def metric(base, test):
        return {'max_logit_gap': float((test-base).abs().max()),
                'mean_abs_logit_gap': float((test-base).abs().mean()),
                'kl': float((base.softmax(-1)*(base.log_softmax(-1)-test.log_softmax(-1))).sum()),
                'top1': int(test.argmax())}

    def replace(recipient, donor, selected):
        out = deepcopy(recipient)
        for idx, name in selected:
            target, source = getattr(out.layers[idx], name), getattr(donor.layers[idx], name)
            if target is None or source is None:
                raise ValueError(f'missing cache component {idx}:{name}')
            target.copy_(source)
        return out

    for text, target_layer, head in CASES:
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        prefix, forced = ids[:, :4], ids[:, 4:5]
        baseline = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        layer = model.model.language_model.layers[target_layer].linear_attn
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
        base_logits = decode(forced, baseline)
        full_logits = decode(forced, changed)
        available = [(i, name) for i in range(target_layer+1, len(baseline.layers)) for name in COMPONENTS
                     if getattr(baseline.layers[i], name, None) is not None]
        groups = {'attention_kv': [c for c in available if c[1] in ('keys', 'values')],
                  'recurrent_state': [c for c in available if c[1] == 'recurrent_states'],
                  'convolution_state': [c for c in available if c[1] == 'conv_states'],
                  'all_downstream': available}
        groups.update({f'layer_{i}': [c for c in available if c[0] == i]
                       for i in range(target_layer+1, len(baseline.layers))})
        observations = {}
        for name, selected in groups.items():
            if not selected:
                continue
            restored = decode(forced, replace(changed, baseline, selected))
            transplanted = decode(forced, replace(baseline, changed, selected))
            observations[name] = {'components': [[i, part] for i, part in selected],
                                  'restore': metric(base_logits, restored),
                                  'transplant': metric(base_logits, transplanted),
                                  'restore_distance_from_full': metric(full_logits, restored)}
        all_changed = [(i, name) for i in range(target_layer, len(baseline.layers)) for name in COMPONENTS
                       if getattr(baseline.layers[i], name, None) is not None]
        full_restored = decode(forced, replace(changed, baseline, all_changed))
        full_transplanted = decode(forced, replace(baseline, changed, all_changed))
        row = {'prompt': text, 'target_layer': target_layer, 'head': head,
               'prefix_token_ids': prefix[0].tolist(), 'forced_token_id': int(forced[0, 0]),
               'full': metric(base_logits, full_logits), 'groups': observations,
               'all_target_and_downstream_restore': metric(base_logits, full_restored),
               'all_target_and_downstream_transplant_distance_from_full': metric(full_logits, full_transplanted)}
        rows.append(row)
        print(f'Completed downstream cache trace for layer {target_layer}, head {head}', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 comparison',
            'selection': 'two cases chosen after inspecting earlier rescue outcomes', 'cases': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
