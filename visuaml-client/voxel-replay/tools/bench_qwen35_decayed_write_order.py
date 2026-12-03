"""Test a decay-aware two-write identity on captured Qwen3.5 activations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

PROMPTS = ('The botanist opened the greenhouse at sunrise and found a note.',
           'A mechanic checked the aircraft before takeoff in the rain.',
           'The archive code is red moon and the door is locked.')
LAYERS = (0, 8, 16)


def write(state, key, value, beta, decay):
    decayed = decay * state
    return decayed + beta * torch.outer(key, value - key @ decayed)


def predicted(state, a, b, x, y, alpha, beta, da, db):
    overlap = a @ b
    ua, ub = a @ state, b @ state
    return (alpha*(db-1)*torch.outer(a, x) + beta*(1-da)*torch.outer(b, y)
            + alpha*beta*overlap*(da*torch.outer(a, y-db*ub) - db*torch.outer(b, x-da*ua)))


def kernel(state, keys, values, betas, decays):
    keys = torch.stack(keys).float()[None, :, None, :]
    values = torch.stack(values).float()[None, :, None, :]
    betas = torch.stack(betas).float()[None, :, None]
    g = torch.stack(decays).float().log()[None, :, None]
    _, final = torch_recurrent_gated_delta_rule(keys, keys, values, g, betas,
                                               state.float()[None, None], True, False)
    return final[0, 0].double()


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    captured, old = {}, {}
    for index in LAYERS:
        layer = model.model.language_model.layers[index].linear_attn
        old[index] = layer.chunk_gated_delta_rule
        def wrapper(q, k, v, _i=index, **kwargs):
            captured[_i] = tuple(t.detach().double().clone() for t in (k, v, kwargs['g'], kwargs['beta']))
            return old[_i](q, k, v, **kwargs)
        layer.chunk_gated_delta_rule = wrapper
    rows = []
    try:
        for text in PROMPTS:
            captured.clear()
            ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            for index in LAYERS:
                keys, values, g, betas = captured[index]
                keys = keys / (keys.square().sum(dim=-1, keepdim=True)+1e-6).sqrt()
                if keys.shape[1] < 4:
                    raise ValueError('prompt too short')
                for head in range(keys.shape[2]):
                    state = torch.zeros(keys.shape[-1], values.shape[-1], dtype=torch.float64)
                    for i in range(2):
                        state = write(state, keys[0, i, head], values[0, i, head],
                                      betas[0, i, head], g[0, i, head].exp())
                    a, b = keys[0, 2, head], keys[0, 3, head]
                    x, y = values[0, 2, head], values[0, 3, head]
                    alpha, beta = betas[0, 2, head], betas[0, 3, head]
                    da, db = g[0, 2, head].exp(), g[0, 3, head].exp()
                    actual = write(write(state, a, x, alpha, da), b, y, beta, db) - write(write(state, b, y, beta, db), a, x, alpha, da)
                    analytic = predicted(state, a, b, x, y, alpha, beta, da, db)
                    real_kernel = kernel(state, (a, b), (x, y), (alpha, beta), (da, db)) - kernel(state, (b, a), (y, x), (beta, alpha), (db, da))
                    # Gram-Schmidt is an explicit counterfactual; it is not a natural model token.
                    orth = b - a * ((a @ b)/(a @ a))
                    orth = orth / orth.norm() * b.norm()
                    orth_decay = predicted(state, a, orth, x, y, alpha, beta, da, db)
                    orth_no_decay = predicted(state, a, orth, x, y, alpha, beta, da.new_tensor(1), db.new_tensor(1))
                    orth_executed = write(write(state, a, x, alpha, da), orth, y, beta, db) - write(write(state, orth, y, beta, db), a, x, alpha, da)
                    one = da.new_tensor(1)
                    orth_executed_no_decay = write(write(state, a, x, alpha, one), orth, y, beta, one) - write(write(state, orth, y, beta, one), a, x, alpha, one)
                    rows.append({'prompt': text, 'layer': index, 'head': head, 'positions': [2, 3],
                                 'key_overlap': float(a@b), 'decays': [float(da), float(db)],
                                 'actual_order_norm': float(actual.norm()),
                                 'prediction_max_abs_error': float((actual-analytic).abs().max()),
                                 'kernel_max_abs_error': float((real_kernel-analytic).abs().max()),
                                 'orthogonal_overlap': float(a@orth),
                                 'orthogonal_with_decay_norm': float(orth_decay.norm()),
                                 'orthogonal_without_decay_norm': float(orth_no_decay.norm()),
                                 'orthogonal_execution_error': float((orth_decay-orth_executed).abs().max()),
                                 'orthogonal_no_decay_execution_norm': float(orth_executed_no_decay.norm())})
            print(f'Captured write pairs: {text}', flush=True)
    finally:
        for index in LAYERS:
            model.model.language_model.layers[index].linear_attn.chunk_gated_delta_rule = old[index]
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'captured float32, analytical replay float64, kernel float32',
            'prompts': PROMPTS, 'layers': LAYERS, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
