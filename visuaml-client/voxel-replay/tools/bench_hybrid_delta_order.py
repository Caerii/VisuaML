"""Measure when swapping two writes changes held-out memory reads."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench_hybrid_refinement_gate import OBJECTIVES, logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, State, desired_labels, episode
from visuaml.fast_weights.delta_order import delta_write_commutator
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


DRAWS = 160
SLOTS = 14
DOSE = .65
CUSHION = 1e-5


def affine_write(state, key, value, strength):
    return state + strength * torch.outer(key, value - key @ state)


def measure_reads(scores_ab, scores_ba, predicted, labels, counts):
    ab, ba = scores_ab.argmax(-1), scores_ba.argmax(-1)
    stable = ab.eq(ba)
    top_two = scores_ba.topk(2, dim=-1).values
    bound = predicted.amax(-1) - predicted.amin(-1)
    certified = (top_two[..., 0] - top_two[..., 1]) > bound + CUSHION
    assert bool((~certified | stable).all())
    counts.update({
        "reads": ab.numel(),
        "different_winners": int((~stable).sum()),
        "different_protected_winners": int((~stable[..., 2:]).sum()),
        "certified": int(certified.sum()),
        "certified_protected": int(certified[..., 2:].sum()),
        "protected_reads": stable[..., 2:].numel(),
        "joint_ab": int(ab.eq(labels).all(-1).sum()),
        "joint_ba": int(ba.eq(labels).all(-1).sum()),
        "charts": ab.shape[0],
    })


def clipped_predict(state, a, b, x, y):
    # The other write changes a residual only by the address pairing times
    # its first payload. Clipping is then reapplied to the new residual.
    def cap(residual):
        return residual / (residual.norm() / DOSE).clamp_min(1)

    ra, rb = x - a @ state, y - b @ state
    overlap = a @ b
    u, v = cap(ra), cap(rb)
    return (torch.outer(a, u - cap(ra - overlap * v))
            + torch.outer(b, cap(rb - overlap * u) - v))


def weakest_margin(scores, labels):
    correct = scores.gather(-1, labels[:, None]).squeeze(-1)
    rivals = scores.scatter(-1, labels[:, None], -torch.inf).amax(-1)
    return (correct - rivals).amin()


def measure(model, item, g, counts, peaks):
    source = model.prefill(item.keys, item.old, item.chart_a)
    state = source.recurrent[0]
    a, b = source.address[0, :2]
    x, y = F.one_hot(item.replacements[0, :2], source.facts.shape[-1]).float()
    strength = float(model.delta.write_logits[1].sigmoid())
    charts = torch.stack((item.chart_b[0], 1.25 * F.normalize(
        torch.randn(item.chart_b.shape[1:], generator=g), dim=-1)))
    queries = model.encode(item.keys.expand(len(charts), -1), charts)
    scale = model.delta.output_scale.exp() * (1 - model.attention_weight.sigmoid())
    labels = desired_labels(item, 2)[0]

    ab = affine_write(affine_write(state, a, x, strength), b, y, strength)
    ba = affine_write(affine_write(state, b, y, strength), a, x, strength)
    predicted = delta_write_commutator(*(v.numpy() for v in (state, a, x)), strength,
                                       b.numpy(), y.numpy(), strength)
    orthogonal = F.normalize(b - a * ((a @ b) / (a @ a)), dim=0)
    orth_ab = affine_write(affine_write(state, a, x, strength), orthogonal, y, strength)
    orth_ba = affine_write(affine_write(state, orthogonal, y, strength), a, x, strength)
    peaks["orthogonal_control_error"] = max(peaks["orthogonal_control_error"],
                                           float((orth_ab - orth_ba).abs().max()))
    assert peaks["orthogonal_control_error"] < CUSHION

    order = [1, 0, *range(2, SLOTS)]
    reversed_source = State(source.address[:, order], source.facts[:, order], source.recurrent)
    clip_ab = model.edit(source, item.replacements, 2, DOSE)[0]
    clip_ba = model.edit(reversed_source, item.replacements[:, order], 2, DOSE)[0]
    predicted_clip = clipped_predict(state, a, b, x, y)

    policies = (
        ("affine", ab - state, ba - state, torch.from_numpy(predicted).float()),
        ("clipped", clip_ab, clip_ba, predicted_clip),
    )
    for name, forward, reverse, delta in policies:
        state_error = float((forward - reverse - delta).abs().max())
        forward_scores = logits(model, source, queries, forward)
        reverse_scores = logits(model, source, queries, reverse)
        predicted_scores = scale * (queries @ delta)
        read_error = float((forward_scores - reverse_scores - predicted_scores).abs().max())
        assert state_error < CUSHION and read_error < CUSHION
        peaks[f"{name}_state_error"] = max(peaks[f"{name}_state_error"], state_error)
        peaks[f"{name}_read_error"] = max(peaks[f"{name}_read_error"], read_error)
        peaks[f"{name}_state_signal"] = max(peaks[f"{name}_state_signal"], float(delta.abs().max()))
        measure_reads(forward_scores, reverse_scores, predicted_scores, labels, counts[name])
        # Select an order on the source chart, with no holdout read or second
        # forward evaluation used in the selection.
        source_queries = source.address[0]
        source_ba = logits(model, source, source_queries, reverse)
        source_ab = source_ba + scale * (source_queries @ delta)
        choose_ab = bool(weakest_margin(source_ab, labels) > weakest_margin(source_ba, labels))
        correct_ab = forward_scores.argmax(-1).eq(labels).all(-1)
        correct_ba = reverse_scores.argmax(-1).eq(labels).all(-1)
        counts[name].update({
            "selected_ab_episodes": int(choose_ab),
            "joint_selected": int((correct_ab if choose_ab else correct_ba).sum()),
            "joint_oracle": int((correct_ab | correct_ba).sum()),
        })


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    artifact_sha = sha256(checkpoint.read_bytes()).hexdigest()
    by_seed, totals = {}, {}
    for objective in OBJECTIVES:
        counts = {name: Counter() for name in ("affine", "clipped")}
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed + 75607)
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            draws = {name: Counter() for name in counts}
            peaks = Counter()
            for _ in range(DRAWS):
                measure(model, episode(g, SLOTS, .65, batch=1), g, draws, peaks)
            by_seed[f"{seed}:{objective}"] = {"counts": draws, "maxima": peaks}
            for name in counts:
                counts[name].update(draws[name])
        totals[objective] = counts
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.write_order.{objective}", "motif",
                              "Write order depends on whether the second residual changes",
                              tags=("recurrent_delta", "write_order", "interference", objective),
                              evidence={"artifact_sha256": artifact_sha, "measurements": counts,
                                        "scope": "two fixed-address writes and fresh query charts"})
        for objective, counts in totals.items()
    ])
    return {"artifact_sha256": artifact_sha, "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "episodes_per_checkpoint": DRAWS, "clipped_dose": DOSE, "numerical_cushion": CUSHION,
            "holdout_distortions": [.65, 1.25], "per_seed": by_seed, "totals": totals,
            "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf8")
