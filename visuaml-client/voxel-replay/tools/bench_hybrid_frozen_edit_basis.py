"""Measure what a frozen edit basis can express after query addresses move."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench_hybrid_refinement_gate import OBJECTIVES, READS, logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from visuaml.fast_weights.algebra import protected_edit
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


EPISODES = 192
CAP = .65
DISTORTION = (.4, .95, 1.55)
POLICIES = ("frozen_direction", "frozen_basis", "add_target_address", "refresh")


def span(rows):
    _, s, vh = np.linalg.svd(rows, full_matrices=False)
    keep = s > max(float(s[0]), 1e-30) * 1e-8
    return vh[keep].T


def plan(queries, basis, contrast, demand):
    q = queries @ basis
    candidate = protected_edit(q[0], contrast, q[1:])
    if candidate.matrix is None:
        return np.zeros((len(queries[0]), len(contrast))), 0.
    change = basis @ candidate.matrix
    change *= min(demand, CAP/np.linalg.norm(change))
    return change, candidate.residual_address


def required(scores, contrast, target, read_scale):
    competitors = np.arange(len(scores)) != target
    denominator = read_scale * (contrast[target]-contrast[competitors])
    return max(0., float(np.max((.03-scores[target]+scores[competitors])/denominator)))


@torch.no_grad()
def measure(model, item, rng, counters):
    source = model.prefill(item.keys, item.old, item.chart_a)
    base_q = source.address[0,:READS]
    original = item.old[0,:READS]
    new = original.clone()
    new[0] = item.replacements[0,0]
    current, desired = map(int, (original[0],new[0]))
    zero = torch.zeros_like(source.recurrent[0])
    src = logits(model, source, base_q, zero)
    if not torch.equal(src.argmax(-1), original):
        return
    gain = float((1-model.attention_weight.sigmoid()) * model.delta.output_scale.exp())
    base = base_q.double().numpy()
    contrast = np.zeros(source.facts.shape[-1])
    contrast[desired], contrast[current] = 1., -1.
    contrast /= np.linalg.norm(contrast)
    original_basis = span(base)
    full = np.eye(base.shape[1])
    seed, _ = plan(base, full, contrast, required(src[0].double().numpy(), contrast, desired, gain))
    # Reuse the source edit verbatim, or solve for new coefficients in its frozen geometry.
    for distortion, total in zip(DISTORTION,counters,strict=True):
        chart = distortion * F.normalize(torch.randn(item.chart_a.shape, generator=rng), dim=-1)
        queries = model.encode(item.keys, chart)[0,:READS]
        scores = logits(model, source, queries, zero)
        total["draws"] += 1
        if not torch.equal(scores.argmax(-1), original):
            continue
        total["eligible"] += 1
        q = queries.double().numpy()
        target = required(scores[0].double().numpy(), contrast, desired, gain)
        augmented = span(np.vstack((base, q[:1])))
        repaired, ceiling = plan(q, full, contrast, target)
        reused, small = plan(q, original_basis, contrast, target)
        widened, middle = plan(q, augmented, contrast, target)
        if not small <= middle+1e-7 or not middle <= ceiling+1e-7:
            raise AssertionError("Extending the available edit space lowered its maximum gain.")
        total["rank_four_gain_fraction_sum"] += small/max(ceiling,1e-30)
        total["rank_five_gain_fraction_sum"] += middle/max(ceiling,1e-30)
        for name, state in zip(POLICIES, (seed,reused,widened,repaired), strict=True):
            if np.linalg.norm(state) > CAP+1e-8:
                raise AssertionError("State write exceeded its norm budget.")
            prediction = logits(model, source, queries, torch.as_tensor(state, dtype=zero.dtype)).argmax(-1)
            total[f"{name}_joint"] += bool(torch.equal(prediction,new))
            total[f"{name}_guard"] += bool(torch.equal(prediction[1:],new[1:]))


def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path, weights_only=True, map_location="cpu")
    by_model, totals = {}, {}
    for objective in OBJECTIVES:
        aggregate = [Counter() for _ in DISTORTION]
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed+872391)
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            counts = [Counter() for _ in DISTORTION]
            for _ in range(EPISODES):
                measure(model, episode(g,14,.65,batch=1),g,counts)
            by_model[f"{seed}:{objective}"] = [dict(c) for c in counts]
            for a,b in zip(aggregate,counts,strict=True):
                a.update(b)
        totals[objective] = [dict(c) for c in aggregate]
    h = sha256(path.read_bytes()).hexdigest()
    idx = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.frozen_edit_geometry.{model}", "motif",
                              "Frozen edit directions under query-address shift",
                              tags=("recurrent_delta","edit_basis","address_shift",model),
                              evidence={"artifact_sha256":h,"distortion":DISTORTION,"results":counts})
        for model,counts in totals.items()
    ])
    return {"artifact_sha256": h, "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "cap": CAP, "distortion": DISTORTION, "episodes_per_checkpoint": EPISODES,
            "totals": totals, "by_model": by_model, "motif_catalogue": idx.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2,allow_nan=False)+"\n", encoding="utf8")
