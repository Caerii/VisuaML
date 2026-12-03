"""Test whether sentinel difficulty predicts recall failure across query charts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench_composed_edit_guards import least_norm_inequalities
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from visuaml.fast_weights.constraints import address_basis
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


DRAWS = 384
READS = 4
SEED_DOSE = .65
RADIUS = .35
DESIRED_MARGIN = .5
NEAR = .40
HARD = 1.25
SHIFTS = (.65, .9, 1.25, 1.60)
POLICIES = ("seed", "always", "near_gate", "hard_gate", "hard_margin")
OBJECTIVES = ("recall", "local", "cross_context")


def logits(model, source, queries, offset):
    alpha = model.attention_weight.sigmoid()
    a = (model.temperature.exp() * queries @ source.address[0].T).softmax(-1) @ source.facts[0]
    return model.delta.output_scale.exp() * (alpha * a + (1-alpha) * (queries @ (source.recurrent[0]+offset)))


def margin(scores, target):
    rival = scores.clone()
    rival[..., target] = -torch.inf
    return scores[..., target] - rival.max(-1).values


def increase(model, source, seed, queries, scores, labels):
    """Smallest contrast edit that attains both target margins at fixed guards."""
    target = int(labels[0])
    desired = torch.zeros(scores.shape[-1])
    current = int(source.facts[0,0].argmax())
    desired[target], desired[current] = 1., -1.
    desired /= desired.norm()
    alpha = model.attention_weight.sigmoid()
    scale = float(model.delta.output_scale.exp()*(1-alpha))
    stable = torch.cat([chart[1:] for chart in queries]).double().numpy()
    focus = queries[:, 0].double().numpy()
    # The difference from every rival increases with the same signed left factor.
    needed = (DESIRED_MARGIN-score_delta(scores[:, 0], target)).clamp_min(0)
    needed = (needed[:, torch.arange(scores.shape[-1]) != target] /
              (scale*(desired[target]-desired)[torch.arange(scores.shape[-1]) != target])).amax(-1)
    basis, witness = address_basis(focus, stable, rank=2)
    if not witness["edit_rank"]:
        return seed
    step = least_norm_inequalities(focus @ basis, needed.double().numpy())
    if step is None:
        return seed
    patch = torch.outer(torch.tensor(basis @ step, dtype=seed.dtype), desired)
    patch *= RADIUS/patch.norm().clamp_min(RADIUS)
    return seed + patch


def score_delta(scores, target):
    return scores[:, target, None] - scores


def measure(model, item, charts, counts):
    source = model.prefill(item.keys, item.old, item.chart_a)
    original = item.old[0, :READS]
    labels = original.clone()
    labels[0] = item.replacements[0, 0]
    fitted = torch.cat([source.address[:, :READS],
                        model.encode(item.keys.expand(len(charts), -1), charts)[:, :READS]])
    zero = torch.zeros_like(source.recurrent[0])
    if not torch.equal(logits(model, source, fitted[0], zero).argmax(-1), original):
        counts["ineligible"] += 1
        return
    counts["eligible"] += 1
    seed = model.edit(source, item.replacements, 1, SEED_DOSE)[0]
    # Source, near sentinel, hard sentinel and four independent held-out charts.
    before = logits(model, source, fitted, seed)
    if not torch.equal(before[0].argmax(-1), labels):
        counts["seed_rejected"] += 1
        return
    counts["admitted"] += 1
    first = before.argmax(-1)
    near_fail = not bool(first[1].eq(labels).all())
    hard_fail = not bool(first[2].eq(labels).all())
    gated = {"seed": False, "always": True, "near_gate": near_fail, "hard_gate": hard_fail,
             "hard_margin": hard_fail or float(margin(before[2,0], int(labels[0]))) < DESIRED_MARGIN}
    bad = bool((~first[3:].eq(labels).all(-1)).any())
    counts["seed_any_holdout_failure"] += bad
    counts["near_sentinel_failure"] += near_fail
    counts["hard_sentinel_failure"] += hard_fail
    counts["near_caught_failure"] += near_fail and bad
    counts["hard_caught_failure"] += hard_fail and bad
    optimized = increase(model, source, seed, fitted[[0,2]], before[[0,2]], labels)
    after = logits(model, source, fitted, optimized)
    winning = after.argmax(-1)
    good = bool(winning[0].eq(labels).all() and winning[2,1:].eq(labels[1:]).all())
    better = float(margin(after[2,0], int(labels[0]))) > float(margin(before[2,0], int(labels[0])))
    use = good and better
    counts["accepted_refinements"] += use
    start_ok = first[3:].eq(labels).all(-1)
    start_guards = first[3:,1:].eq(labels[1:]).all(-1)
    for policy, called in gated.items():
        predictions = winning if called and use else first
        same = predictions[3:].eq(labels)
        counts[f"{policy}_calls"] += called
        counts[f"{policy}_joint"] += int(same.all(-1).sum())
        guarded = same[:,1:].all(-1)
        joint = same.all(-1)
        counts[f"{policy}_guards"] += int(guarded.sum())
        counts[f"{policy}_new_joint"] += int((joint & ~start_ok).sum())
        counts[f"{policy}_lost_joint"] += int((~joint & start_ok).sum())
        counts[f"{policy}_lost_guards"] += int((~guarded & start_guards).sum())
        for i, ok in enumerate(same.all(-1)):
            counts[f"{policy}_shift_{SHIFTS[i]}"] += bool(ok)


@torch.no_grad()
def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path, weights_only=True, map_location="cpu")
    model_sha = sha256(path.read_bytes()).hexdigest()
    by_seed, totals = {}, {}
    for objective in OBJECTIVES:
        total = Counter()
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed+49813)
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            counts = Counter()
            for i in range(DRAWS):
                item = episode(g, 14, .65, batch=1)
                directions = F.normalize(torch.randn(6, *item.chart_a.shape[1:], generator=g), dim=-1)
                chart = directions * torch.tensor([NEAR,HARD,*SHIFTS])[:,None,None]
                measure(model, item, chart, counts)
            assert counts["admitted"] + counts["seed_rejected"] == counts["eligible"]
            by_seed[f"{seed}:{objective}"] = dict(counts)
            total.update(counts)
        totals[objective] = dict(total)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.sentinel_refinement.{name}", "motif",
                              "Sentinel difficulty and transfer failure",
                              tags=("recurrent_delta", "verified_seed", "refinement_gate", name),
                              evidence={"artifact_sha256": model_sha, "measurements": result,
                                        "scope": "held-out chart advice for admitted state edits"})
        for name, result in totals.items()
    ])
    return {"artifact_sha256": model_sha, "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "per_seed": by_seed, "totals": totals, "episodes_per_checkpoint": DRAWS,
            "sentinel_shifts": (NEAR, HARD), "holdout_shifts": SHIFTS,
            "policies": POLICIES, "seed_dose": SEED_DOSE, "correction_radius": RADIUS,
            "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint), indent=2, allow_nan=False)+"\n", encoding="utf8")
