"""Test fixed-token memory-difference propagation inside a live Qwen3.5 model."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from visuaml.fast_weights.delta_stability import delta_difference_gain

TEXTS = ('A research team crossed the valley before dawn to observe the migrating birds. '
         'They set up their instruments beside a stream and waited quietly as the sun rose above the hills.',
         'At the workshop a craftsperson repaired an old clock with several delicate tools. '
         'After replacing the spring, she listened carefully and compared its ticking with a second clock.')
LAYERS, HEADS, PREFIX, HORIZON = (0, 8, 16), (0, 7), 12, 8


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(9732)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    rows = []
    for text_index, text in enumerate(TEXTS):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < PREFIX+HORIZON:
            raise ValueError('text is too short for the fixed continuation')
        for index in LAYERS:
            layer = model.model.language_model.layers[index].linear_attn
            original = layer.recurrent_gated_delta_rule
            captured = {}
            def capture(q, k, v, **kwargs):
                captured['operands'] = tuple(x.detach().clone() for x in (q, k, v, kwargs['g'], kwargs['beta']))
                return original(q, k, v, **kwargs)
            layer.recurrent_gated_delta_rule = capture
            try:
                start = model(input_ids=ids[:, :PREFIX], use_cache=True).past_key_values

                def rollout(cache):
                    trajectory = []
                    for t in range(HORIZON):
                        output = model(input_ids=ids[:, PREFIX+t:PREFIX+t+1], past_key_values=cache,
                                       use_cache=True, logits_to_keep=1)
                        cache = output.past_key_values
                        trajectory.append({'state': cache.layers[index].recurrent_states.detach().clone(),
                                           'operands': tuple(x.detach().clone() for x in captured['operands']),
                                           'logits': output.logits[0, -1].double().clone()})
                    return trajectory

                reference = rollout(deepcopy(start))
                for head in HEADS:
                    first_key = reference[0]['operands'][1][0, 0, head].double()
                    first_key /= (first_key.square().sum()+1e-6).sqrt()
                    seed = torch.randn_like(first_key)
                    orthogonal = seed - first_key*(seed@first_key)/(first_key@first_key)
                    value_dir = torch.randn(reference[0]['state'].shape[-1], dtype=torch.float64)
                    value_dir /= value_dir.norm()
                    for direction, key_dir in (('aligned', first_key), ('orthogonal', orthogonal)):
                        cache = deepcopy(start)
                        before = cache.layers[index].recurrent_states[0, head].double().clone()
                        perturb = torch.outer(key_dir/key_dir.norm(), value_dir)*.1
                        cache.layers[index].recurrent_states[0, head].add_(perturb.float())
                        # Float32 storage rounds the injected perturbation; use the
                        # actual stored difference as the analytical initial state.
                        diff = cache.layers[index].recurrent_states[0, head].double()-before
                        initial_norm = float(diff.norm())
                        modified = rollout(cache)
                        norm_trace, bounds, tvs, operand_gaps, pred_errors, greedy = [], [], [], [], [], []
                        bound = initial_norm
                        for native, changed in zip(reference, modified, strict=True):
                            nq, nk, nv, ng, nb = native['operands']
                            ck = nk[0, 0, head].double()
                            ck /= (ck.square().sum()+1e-6).sqrt()
                            strength, decay = float(nb[0, 0, head]), float(ng[0, 0, head].double().exp())
                            diff = decay*(diff-strength*torch.outer(ck, ck@diff))
                            bound *= delta_difference_gain(ck.numpy(), strength, decay)
                            actual = changed['state'][0, head].double()-native['state'][0, head].double()
                            pred_errors.append(float((actual-diff).abs().max()))
                            norm_trace.append(float(actual.norm()))
                            bounds.append(bound)
                            operand_gaps.append(max(float((a-b).abs().max()) for a, b in
                                                    zip(native['operands'], changed['operands'], strict=True)))
                            a, b = native['logits'], changed['logits']
                            tvs.append(float((a.softmax(-1)-b.softmax(-1)).abs().sum()/2))
                            greedy.append(bool(a.argmax()!=b.argmax()))
                        rows.append({'text_index': text_index, 'layer': index, 'head': head, 'direction': direction,
                                     'initial_norm': initial_norm, 'memory_norms': norm_trace, 'bounds': bounds,
                                     'operand_max_gaps': operand_gaps, 'prediction_max_errors': pred_errors,
                                     'output_total_variation': tvs, 'greedy_disagreements': greedy})
                print(f'Live stability text {text_index+1}/{len(TEXTS)}, layer {index} complete', flush=True)
            finally:
                layer.recurrent_gated_delta_rule = original
    summary = {direction: {'cases': len(selected),
                           'median_final_fraction': statistics.median(r['memory_norms'][-1]/r['initial_norm'] for r in selected),
                           'median_max_tv': statistics.median(max(r['output_total_variation']) for r in selected)}
               for direction in ('aligned', 'orthogonal')
               for selected in ([r for r in rows if r['direction']==direction],)}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 analysis', 'texts': TEXTS, 'layers': LAYERS,
            'heads': HEADS, 'prefix': PREFIX, 'horizon': HORIZON, 'seed': 9732,
            'intervention': 'rank-one recurrent-state perturbation, norm 0.1 before float32 storage',
            'summary': summary, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'library_sha256': sha256(Path(__file__).parents[2].joinpath('backend/visuaml/fast_weights/delta_stability.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
