"""Certificates for multiple fixed-query writes to a trained hybrid memory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from train_tiny_fast_weights import VALUES

STEPS = (1, 2, 4, 8)
DOSE = .65
TOLERANCE = 1e-4
BATCHES = 24


def certificate(clean, per_write):
    """Return label-free certificates for the clean winner in exact arithmetic.

    clean: [..., classes]; per_write: [writes, ..., classes], already scaled.
    Positive slack means strict preservation. A finite-precision margin is
    required by the caller; this function is not an interval-arithmetic proof.
    """
    winner = clean.argmax(-1)
    initial = clean.gather(-1, winner.unsqueeze(-1))
    margins = initial - clean
    mask = F.one_hot(winner, clean.shape[-1]).bool()
    min_margin = margins.masked_fill(mask, float('inf')).amin(-1)
    individual_ranges = per_write.amax(-1) - per_write.amin(-1)
    triangle = individual_ranges.sum(0)
    aggregate = per_write.sum(0)
    combined_range = aggregate.amax(-1) - aggregate.amin(-1)
    delta_winner = aggregate.gather(-1, winner.unsqueeze(-1))
    signed_slack = (margins + delta_winner - aggregate).masked_fill(mask, float('inf')).amin(-1)
    return winner, min_margin - triangle, min_margin - combined_range, signed_slack, triangle, combined_range


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    native = torch.load(checkpoint, map_location='cpu', weights_only=True)
    rows = []
    for seed in SEEDS:
        model = HybridMemory().eval()
        model.load_state_dict(native[f'{seed}:cross_context'])
        generator = torch.Generator().manual_seed(seed + 1_935_721)
        totals = {n: {k: 0 for k in ('reads','clean_correct','stable','triangle_certified',
                  'aggregate_certified','signed_certified','triangle_false_positive',
                  'aggregate_false_positive','signed_false_positive','bound_order_violations')}
                  for n in STEPS}
        max_formula_error, max_patch_error = 0., 0.
        t0 = perf_counter()
        for _ in range(BATCHES):
            item = episode(generator, 14, 1.25)
            source = model.prefill(item.keys, item.old, item.chart_a)
            target = model.prefill(item.keys, item.old, item.chart_b)
            clean = model.logits(target)
            offset = torch.zeros_like(source.recurrent)
            parts = []
            scale = model.delta.output_scale.exp() * (1 - model.attention_weight.sigmoid())
            for i in range(max(STEPS)):
                address = source.address[:, i:i+1]
                residual = F.one_hot(item.replacements[:,i], VALUES).float() - (address @ (source.recurrent + offset)).squeeze(1)
                residual = residual / (residual.norm(dim=-1, keepdim=True) / DOSE).clamp_min(1)
                offset = offset + address.transpose(-1,-2) * residual[:,None]
                alignment = (target.address @ address.transpose(-1,-2)).squeeze(-1)
                parts.append(scale * alignment.unsqueeze(-1) * residual[:,None,:])
                n = i + 1
                if n not in STEPS:
                    continue
                independently_built = model.edit(source, item.replacements, n, DOSE)
                max_patch_error = max(max_patch_error, float((offset-independently_built).abs().max()))
                actual = model.logits(target, offset)
                shifts = torch.stack(parts)
                max_formula_error = max(max_formula_error, float((actual-clean-shifts.sum(0)).abs().max()))
                winner, tri, agg, signed, tri_bound, agg_bound = certificate(clean, shifts)
                protected = torch.arange(item.keys.shape[1])[None,:] >= n
                protected = protected.expand_as(winner)
                eligible = protected & (winner == item.old)
                stable = actual.argmax(-1) == winner
                certs = [x > TOLERANCE for x in (tri,agg,signed)]
                t = totals[n]
                t['reads'] += int(protected.sum()); t['clean_correct'] += int(eligible.sum())
                t['stable'] += int((eligible & stable).sum())
                for name, cert in zip(('triangle','aggregate','signed'),certs,strict=True):
                    t[name+'_certified'] += int((eligible & cert).sum())
                    t[name+'_false_positive'] += int((eligible & cert & ~stable).sum())
                t['bound_order_violations'] += int((protected & (agg_bound > tri_bound + TOLERANCE)).sum())
        if max_formula_error > TOLERANCE or max_patch_error > TOLERANCE:
            raise RuntimeError('formula or independently built patch differed from actual computation')
        for n in STEPS:
            rows.append({'seed':seed,'writes':n, **totals[n]})
        print(f'Completed checkpoint {seed}',flush=True)
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),
            'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
            'torch':torch.__version__,'device':'cpu','seeds':SEEDS,'generator_seed_offset':1935721,
            'batches_per_seed':BATCHES,'slots':14,'distortion':1.25,'dose':DOSE,
            'float_tolerance':TOLERANCE,'max_formula_error':max_formula_error,
            'max_patch_error':max_patch_error,'rows':rows}


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf-8')
