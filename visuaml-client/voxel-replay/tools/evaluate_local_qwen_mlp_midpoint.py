"""Resolve the observed Qwen block 22 midpoint response into gated MLP operations."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_qwen_curvature_transport import (
    OUT as CURVATURE,
    baseline,
    opposed,
    rms,
    score,
    score_midpoint,
)
from evaluate_local_qwen_gate_transport import OUT as GATES, Probe, blocks, row_norm

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-mlp-midpoint.json"
ORIGIN, CUT = 21, 2  # CUT-1 follows attention; CUT follows the targeted MLP.
SCALE = 0.5
WIDTH = 64
PARTS = ("input_normalization", "gate_activation", "path_covariance")
METHODS = ("score_selected", "magnitude", "random")


def paths(mlp, values):
    return mlp.act_fn(mlp.gate_proj(values)), mlp.up_proj(values)


def split_product(ap, am, bp, bm, ac, bc, ar, br):
    """Split mean product minus the product at the true input midpoint."""
    ap, am, bp, bm, ac, bc, ar, br = (
        x.to(torch.float64) for x in (ap, am, bp, bm, ac, bc, ar, br)
    )
    mean_a = (ap + am) / 2
    mean_b = (bp + bm) / 2
    normalization = ac * bc - ar * br
    activation = (mean_a - ac) * bc
    covariance = (ap - am) * (bp - bm) / 4
    up_roundoff = mean_a * (mean_b - bc)
    return torch.stack((normalization, activation, covariance), dim=1), up_roundoff


@torch.no_grad()
def inspect(tape, plus, minus, gradient):
    block = tape.suffix.records[0][0]
    after_p, after_m = (arm.states[CUT - 1] for arm in (plus, minus))
    midpoint = ((after_p.to(torch.float64) + after_m.to(torch.float64)) / 2).to(
        after_p.dtype
    )
    zp, zm = (block.post_attention_layernorm(x) for x in (after_p, after_m))
    zc = ((zp.to(torch.float64) + zm.to(torch.float64)) / 2).to(zp.dtype)
    zr = block.post_attention_layernorm(midpoint)
    ap, bp = paths(block.mlp, zp)
    am, bm = paths(block.mlp, zm)
    ac, bc = paths(block.mlp, zc)
    ar, br = paths(block.mlp, zr)
    idx = tape.final_rows
    parts, roundoff = split_product(*(x[idx] for x in (ap, am, bp, bm, ac, bc, ar, br)))
    weight = block.mlp.down_proj.weight.detach().to(torch.float64)
    cotangent = gradient[CUT][idx].to(torch.float64) @ weight
    midpoint_out = (
        plus.states[CUT].to(torch.float64) + minus.states[CUT].to(torch.float64)
    ) / 2
    reference = midpoint + block.mlp(zr)
    realized = midpoint_out[idx] - reference[idx].to(torch.float64)
    represented = (parts.sum(dim=1) + roundoff) @ weight.T
    denominator = row_norm(realized).clamp_min(1e-10)
    error = row_norm(realized - represented) / denominator
    assert float(error.max()) < 0.002
    return parts, parts * cotangent[:, None, :], weight, error, midpoint_out, realized


def pairs(probe, split, upstream):
    for tape in blocks(probe, split, ORIGIN):
        _, _, gradient = baseline(tape, ORIGIN)
        mask = torch.zeros(tape.product.shape[-1], dtype=torch.bool)
        mask[upstream] = True
        plus, minus = opposed(tape, ORIGIN, mask, SCALE)
        yield tape, plus, minus, inspect(tape, plus, minus, gradient)


def select(probe, upstream):
    projected, energies = [], []
    for _, _, _, (parts, terms, weights, *_) in pairs(probe, "train", upstream):
        projected.append(terms)
        energies.append(parts.abs() * weights.norm(dim=0))
    train = torch.cat(projected)
    total = train.sum(dim=-1)
    part = int(rms(total).argmax())
    importance = (train[:, part] * total[:, part, None]).mean(dim=0)
    magnitude = torch.cat(energies)[:, part].mean(dim=0)
    rng = torch.Generator().manual_seed(84412)
    indices = {
        "score_selected": torch.argsort(importance, descending=True, stable=True)[
            :WIDTH
        ],
        "magnitude": torch.argsort(magnitude, descending=True, stable=True)[:WIDTH],
        "random": torch.randperm(len(magnitude), generator=rng)[:WIDTH],
    }
    target = total[:, part]
    scales = {}
    for method, chosen in indices.items():
        subset = train[:, part, chosen].sum(dim=1)
        scales[method] = float(
            ((target @ subset) / (subset @ subset).clamp_min(1e-15)).clamp(0, 1)
        )
    return part, indices, rms(total), scales


@torch.no_grad()
def replay(tape, initial, correction):
    states = initial.to(tape.suffix.hidden.dtype).clone()
    idx = tape.final_rows
    states[idx] = (initial[idx] - correction).to(states.dtype)
    for block, args, kwargs in tape.suffix.records[1:]:
        states = block(states, *args, **kwargs)
        states = states[0] if isinstance(states, tuple) else states
    return score(tape.suffix.norm(states), tape)


def evaluate(probe):
    saved = json.loads(GATES.read_bytes())
    curvature = json.loads(CURVATURE.read_bytes())
    assert probe.revision == saved["revision"] == curvature["revision"]
    upstream = torch.tensor(
        next(
            x["selected_channels"]["score_selected"]
            for x in saved["layers"]
            if x["layer"] == ORIGIN
        )
    )
    part, selected, train, scales = select(probe, upstream)
    projected, relative_errors, cuts, all_removed = [], [], [], []
    methods = {name: [] for name in (*METHODS, "all_channels")}
    matched = {name: [] for name in METHODS}
    calibrated = {name: [] for name in METHODS}
    component_effects = []
    norm_mismatch = {name: [] for name in METHODS}
    for tape, plus, minus, (parts, terms, weight, error, midpoint, realized) in pairs(
        probe, "test", upstream
    ):
        projected.append(terms.sum(dim=-1))
        relative_errors.append(error)
        before = score_midpoint(tape, plus, minus, CUT - 1)
        after = score_midpoint(tape, plus, minus, CUT)
        zeros = torch.zeros_like(realized)
        assert torch.equal(replay(tape, midpoint, zeros), after)
        all_removed.append(replay(tape, midpoint, realized) - before)
        cuts.append(after - before)
        component = torch.column_stack(
            [
                after - replay(tape, midpoint, parts[:, i] @ weight.T)
                for i in range(len(PARTS))
            ]
        )
        component_effects.append(component)
        methods["all_channels"].append(component[:, part])
        corrections = {
            name: parts[:, part, indices] @ weight[:, indices].T
            for name, indices in selected.items()
        }
        sizes = {name: row_norm(value) for name, value in corrections.items()}
        common = torch.stack(tuple(sizes.values())).amin(dim=0)
        for name, value in corrections.items():
            methods[name].append(after - replay(tape, midpoint, value))
            calibrated[name].append(
                after - replay(tape, midpoint, scales[name] * value)
            )
            budgeted = value * (common / sizes[name].clamp_min(1e-12))[:, None]
            matched[name].append(after - replay(tape, midpoint, budgeted))
            unmodified = midpoint[tape.final_rows].to(tape.suffix.hidden.dtype)
            modified = (midpoint[tape.final_rows] - budgeted).to(unmodified.dtype)
            discrepancy = (
                row_norm(modified - unmodified) - common
            ).abs() / common.clamp_min(1e-12)
            norm_mismatch[name].append(discrepancy)
    scores = torch.cat(projected)
    cuts = torch.cat(cuts)
    reference = next(x for x in curvature["layers"] if x["origin"] == ORIGIN)["test"][
        -1
    ]["finite_replay"]["scores"]
    assert cuts.tolist() == reference
    actual_full = torch.cat(methods["all_channels"])
    finite = torch.cat(component_effects)
    budget_mismatch = {
        key: float(torch.cat(items).max()) for key, items in norm_mismatch.items()
    }
    assert max(budget_mismatch.values()) < 0.01
    closure = torch.cat(all_removed)
    assert float(closure.abs().max()) < 2e-5

    def summarize(rows):
        output = {}
        for name, batches in rows.items():
            value = torch.cat(batches)
            output[name] = {
                "score_effects": value.tolist(),
                "rms": float(rms(value)),
                "remaining_component_fraction": float(
                    rms(actual_full - value) / rms(actual_full)
                ),
            }
        return output

    return {
        "format": "visuaml-local-qwen-mlp-midpoint-v1",
        "revision": probe.revision,
        "origin": ORIGIN,
        "destination": ORIGIN + 1,
        "held_out_rows": len(cuts),
        "parts": PARTS,
        "selected_part": PARTS[part],
        "width": WIDTH,
        "training_component_rms": train.tolist(),
        "test_component_rms": rms(scores).tolist(),
        "test_component_scores": scores.tolist(),
        "finite_component_rms": rms(finite).tolist(),
        "finite_component_scores": finite.tolist(),
        "finite_component_sum_relative_error": float(
            rms(cuts - finite.sum(dim=1)) / rms(cuts)
        ),
        "matched_norm_max_relative_error": budget_mismatch,
        "stage_scores": cuts.tolist(),
        "max_local_reconstruction_relative_error": float(
            torch.cat(relative_errors).max()
        ),
        "max_finite_closure_error": float(closure.abs().max()),
        "selected_part_matches": {name: idx.tolist() for name, idx in selected.items()},
        "unmatched": summarize(methods),
        "norm_matched": summarize(matched),
        "train_calibrated_scales": scales,
        "train_calibrated": summarize(calibrated),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    result = evaluate(probe)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print("Reproduced Qwen MLP component and matched-channel interventions.")
    print(result["selected_part"], result["test_component_rms"])
    print(
        {
            group: {
                name: (
                    round(row["rms"], 6),
                    round(row["remaining_component_fraction"], 6),
                )
                for name, row in result[group].items()
            }
            for group in ("unmatched", "norm_matched")
        }
    )


if __name__ == "__main__":
    main()
