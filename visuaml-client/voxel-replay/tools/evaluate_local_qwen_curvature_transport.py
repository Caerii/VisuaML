"""Locate nonlinear transport after opposed Qwen gate edits."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import torch

from evaluate_local_binding_interactions import LABEL, Probe
from evaluate_local_qwen_gate_transport import (
    OUT as GATE_TRANSPORT,
    blocks,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-qwen-curvature-transport.json"
)
SCALES = (0.25, 0.5)
CONTROL = SCALES[-1]


@dataclass(frozen=True)
class Trace:
    names: tuple[str, ...]
    states: tuple[torch.Tensor, ...]


def trace(suffix, start, origin):
    names = [f"block-{origin}:output"]
    states = [start]
    cursor = start
    for layer, (block, args, kwargs) in enumerate(suffix.records, origin + 1):
        attention = []

        def snapshot(_, norm_args):
            attention.append(norm_args[0])

        handle = block.post_attention_layernorm.register_forward_pre_hook(snapshot)
        try:
            cursor = block(cursor, *args, **kwargs)
        finally:
            handle.remove()
        if isinstance(cursor, tuple):
            cursor = cursor[0]
        assert len(attention) == 1
        names.extend((f"block-{layer}:attention", f"block-{layer}:mlp"))
        states.extend((attention[0], cursor))
    names.append("final-rmsnorm")
    states.append(suffix.norm(cursor))
    return Trace(tuple(names), tuple(states))


def score(final, tape):
    return (final[tape.final_rows].to(torch.float64) * tape.suffix.readout).sum(-1)


def baseline(tape, origin):
    start = tape.suffix.hidden.detach().requires_grad_(True)
    trajectory = trace(tape.suffix, start, origin)
    clean = score(trajectory.states[-1], tape)
    torch.testing.assert_close(clean, tape.clean, atol=0, rtol=0)
    gradient = torch.autograd.grad(clean.sum(), trajectory.states)
    return (
        clean.detach(),
        Trace(trajectory.names, tuple(x.detach() for x in trajectory.states)),
        gradient,
    )


@torch.no_grad()
def opposed(tape, origin, mask, amplitude):
    _, _, plus = tape.replace_columns(mask, 1 + amplitude, 1.0)
    _, _, minus = tape.replace_columns(mask, 1.0, 1 - amplitude)
    return (trace(plus, plus.hidden, origin), trace(minus, minus.hidden, origin))


def projected_midpoints(tape, clean, plus, minus, gradient):
    """Project each midpoint displacement onto the clean score derivative at its cut."""
    assert plus.names == minus.names == clean.names
    projected = []
    for a, b, c, g in zip(
        plus.states, minus.states, clean.states, gradient, strict=True
    ):
        change = (a.to(torch.float64) + b.to(torch.float64)) / 2 - c.to(torch.float64)
        # Full residuals include the effect on padding positions. The final-token
        # score's derivative is zero at every strictly later position.
        projected.append((change * g.to(torch.float64)).sum(dim=(-1, -2)))
    return torch.stack(projected, dim=1)


@torch.no_grad()
def score_midpoint(tape, plus, minus, cut):
    """Replay an actual finite midpoint from a cut with the true suffix."""
    a, b = plus.states[cut], minus.states[cut]
    midpoint = (a.to(torch.float64) + b.to(torch.float64)) / 2
    if cut == len(plus.states) - 1:
        return score(midpoint, tape)
    state = midpoint.to(a.dtype)
    after_attention = cut % 2 == 1
    pos = (cut - 1) // 2 if cut else 0
    if after_attention:
        block = tape.suffix.records[pos][0]
        state = state + block.mlp(block.post_attention_layernorm(state))
    suffix_index = pos + 1 if cut else 0
    for block, args, kwargs in tape.suffix.records[suffix_index:]:
        result = block(state, *args, **kwargs)
        state = result[0] if isinstance(result, tuple) else result
    return score(tape.suffix.norm(state), tape)


def process(probe, origin, indices, split, finite_stage=None):
    values = {scale: [] for scale in SCALES}
    names, finite_checks = None, []
    for tape in blocks(probe, split, origin):
        clean_score, clean, gradient = baseline(tape, origin)
        names = clean.names
        mask = torch.zeros(tape.product.shape[-1], dtype=torch.bool)
        mask[indices] = True
        for scale in SCALES if split == "test" else (CONTROL,):
            plus, minus = opposed(tape, origin, mask, scale)
            score_plus = score(plus.states[-1], tape)
            score_minus = score(minus.states[-1], tape)
            midpoint = (score_plus + score_minus) / 2 - clean_score
            projection = projected_midpoints(tape, clean, plus, minus, gradient)
            innovations = torch.diff(projection, dim=1)
            torch.testing.assert_close(
                projection[:, 0] + innovations.sum(dim=1), midpoint, atol=2e-7, rtol=0
            )
            values[scale].append(
                torch.column_stack((midpoint, projection[:, 0], innovations))
            )
            if scale == CONTROL and finite_stage is not None:
                start = finite_stage
                end = start + 1
                finite = score_midpoint(tape, plus, minus, end) - score_midpoint(
                    tape, plus, minus, start
                )
                finite_checks.append(finite)
    return (
        names,
        {scale: torch.cat(rows) for scale, rows in values.items() if rows},
        (torch.cat(finite_checks) if finite_checks else None),
    )


def rms(values):
    return torch.mean(values.square(), dim=0).sqrt()


def select_groups(terms):
    """Pick units jointly, using their signed sum on the training prompts."""
    target = terms.sum(dim=1, keepdim=True)
    selected = {}
    for size in (1, 3):
        candidates = torch.combinations(torch.arange(terms.shape[1]), r=size)
        squared_error = (terms[:, candidates].sum(dim=-1) - target).square().mean(dim=0)
        selected[str(size)] = candidates[int(squared_error.argmin())].tolist()
    return selected


def group_diagnostics(names, terms, groups):
    target = terms.sum(dim=1)
    return {
        size: {
            "stages": [names[i] for i in indices],
            "residual_fraction": float(
                rms(target - terms[:, indices].sum(dim=1)) / rms(target)
            ),
        }
        for size, indices in groups.items()
    }


def evaluate_origin(probe, frozen):
    origin = frozen["layer"]
    indices = torch.tensor(frozen["selected_channels"]["score_selected"])
    names, training, _ = process(probe, origin, indices, "train")
    contributions = training[CONTROL][:, 2:]
    top = torch.argsort(rms(contributions), descending=True, stable=True)
    dominant = int(top[0])
    groups = select_groups(contributions)
    stages, testing, finite = process(probe, origin, indices, "test", dominant)
    assert stages == names
    by_amplitude = []
    for scale in SCALES:
        all_data = testing[scale]
        midpoint, floor, terms = all_data[:, 0], all_data[:, 1], all_data[:, 2:]
        centered = midpoint - floor
        stages_rms = rms(terms)
        best = int(stages_rms.argmax())
        full = float(rms(centered))
        sign = LABEL.repeat(len(midpoint) // len(LABEL))
        score_shift = (midpoint * sign).mean()
        error_top_one = rms(centered - terms[:, top[:1]].sum(dim=1))
        error_top_three = rms(centered - terms[:, top[:3]].sum(dim=1))
        details = {
            "scale": scale,
            "score_midpoint_rms": float(rms(midpoint)),
            "signed_score_midpoint_mean": float(score_shift),
            "input_roundoff_rms": float(rms(floor)),
            "largest_test_stage": names[best + 1],
            "stage_rms": stages_rms.tolist(),
            "jointly_selected": group_diagnostics(names[1:], terms, groups),
            "stage_signed_means": (terms * sign[:, None]).mean(dim=0).tolist(),
            "one_source_residual_fraction": float(error_top_one) / full,
            "three_source_residual_fraction": float(error_top_three) / full,
            "score_midpoints": midpoint.tolist(),
            "innovations": terms.tolist(),
        }
        if scale == CONTROL:
            projected = terms[:, dominant]
            details["finite_replay"] = {
                "scores": finite.tolist(),
                "rms": float(rms(finite)),
                "adjoint_approximation_relative_error": float(
                    rms(finite - projected) / rms(finite)
                ),
                "same_sign_count": int((finite.sign() == projected.sign()).sum()),
            }
        by_amplitude.append(details)
    old = frozen["controls"]["mixed_final_relative_difference"]
    combined = torch.tensor(
        frozen["methods"]["score_selected"][-1]["scores"], dtype=torch.float64
    )
    clean = torch.tensor(frozen["clean"], dtype=torch.float64)
    explained_ratio = float(2 * rms(testing[CONTROL][:, 0]) / rms(combined - clean))
    assert abs(explained_ratio - old) < 2e-6
    return {
        "origin": origin,
        "prompts": len(combined),
        "stages": names[1:],
        "training_stage_rms": rms(contributions).tolist(),
        "selected_stage": names[dominant + 1],
        "selected_top_three": [names[int(i) + 1] for i in top[:3]],
        "matches_gate_transport_ratio": explained_ratio,
        "test": by_amplitude,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--layer",
        choices=(17, 21),
        type=int,
        help="check one origin without replacing the full receipt",
    )
    args = parser.parse_args()
    if args.write and args.layer is not None:
        parser.error("--write requires both layers")
    torch.set_num_threads(8)
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    initial = json.loads(GATE_TRANSPORT.read_bytes())
    assert probe.revision == initial["revision"]
    selected = [
        frozen
        for frozen in reversed(initial["layers"])
        if args.layer is None or frozen["layer"] == args.layer
    ]
    layers = []
    for frozen in selected:
        row = evaluate_origin(probe, frozen)
        layers.append(row)
        summary = row["test"][-1]
        print(
            row["origin"],
            row["selected_stage"],
            "midpoint RMS",
            round(summary["score_midpoint_rms"], 6),
            "jointly selected",
            summary["jointly_selected"],
            "finite relative error",
            round(summary["finite_replay"]["adjoint_approximation_relative_error"], 6),
            flush=True,
        )
    report = {
        "format": "visuaml-local-qwen-curvature-transport-v1",
        "revision": probe.revision,
        "layers": layers,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_bytes())
        saved["layers"] = [
            r
            for r in saved["layers"]
            if args.layer is None or r["origin"] == args.layer
        ]
        assert json.loads(encoded) == saved
        print("Reproduced local Qwen curvature sources.")


if __name__ == "__main__":
    main()
