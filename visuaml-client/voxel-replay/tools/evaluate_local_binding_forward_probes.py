"""Measure and use a reduced response matrix with forward-only held-out probes."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import (
    ANCHORS,
    OUT as ADJOINT,
    aimed,
    batch_tapes,
    norm_adjoint,
    project_away,
    token_ids,
)
from evaluate_local_binding_gradients import unit
from evaluate_local_binding_interactions import (
    MODELS,
    Probe,
    causal_scores,
    quartets,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-binding-forward-probes.json"
)
DIMENSION = 5
PROTECTED = 3
PROBE_SCALE = 0.08


def training_directions(tapes):
    residuals = []
    for tape in tapes:
        hidden = tape.last_states
        nominal = unit(norm_adjoint(tape.norm, hidden, tape.readout))
        exact = unit(tape.gradient(torch.zeros_like(hidden)))
        residuals.append(exact - (exact * nominal).sum(dim=1, keepdim=True) * nominal)
    _, singular, axes = torch.linalg.svd(torch.cat(residuals), full_matrices=False)
    return axes[: DIMENSION - 1].T, singular[: DIMENSION - 1]


def frame(nominal, additional):
    directions = additional[None].expand(len(nominal), -1, -1)
    return torch.linalg.qr(
        torch.cat((nominal[:, :, None], directions), dim=-1), mode="reduced"
    ).Q


def finite_response(read, directions, step):
    """Measure every score on both sides of each orthonormal direction."""
    columns = []
    for axis in directions.unbind(dim=-1):
        edit = axis * step[:, None]
        columns.append((read(edit) - read(-edit)) / (2 * step[:, None]))
    return torch.stack(columns, dim=-1)


def protected_pairs(weights):
    selected = weights[: 2 * PROTECTED].reshape(PROTECTED, 2, -1)
    return selected[:, 0] - selected[:, 1]


def exact_protected(tape, weights):
    zero = torch.zeros_like(tape.last_states)
    return torch.stack(
        [
            replace(tape, readout=w.expand(len(zero), -1)).gradient(zero)
            for w in weights
        ],
        dim=1,
    )


def batch_read(tape, weights, protected, edit):
    state = tape.final_activations(edit).to(torch.float64)
    direct = (state * tape.readout).sum(dim=1, keepdim=True)
    return torch.cat((direct, state @ protected.T, state @ weights.T), dim=1)


def collect_predictions(
    tape, read, budget, nominal, learned_axes, random_axes, controls
):
    x = tape.last_states
    eps = PROBE_SCALE * budget * x.norm(dim=1)
    base = read(None)
    truth = tape.gradient(torch.zeros_like(x))
    exact_guard = project_away(truth, exact_protected(tape, controls))
    candidates = {
        "normalization": (nominal, None),
        "gradient": (truth, None),
        "exact_gradient_guard": (exact_guard, None),
    }
    diagnostics = {}
    for name, additional in (("trained", learned_axes), ("random", random_axes)):
        axes = frame(nominal, additional)
        jacobian = finite_response(read, axes, eps)
        target = jacobian[:, 0, :]
        measured_guard = jacobian[:, 1 : 1 + PROTECTED, :]
        gradient_coordinates = (axes.transpose(-1, -2) @ truth[:, :, None]).squeeze(-1)
        captured = gradient_coordinates.square().sum(dim=1) / truth.square().sum(dim=1)
        diagnostics[name] = {
            "mean_projected_gradient_energy": float(captured.mean()),
            "mean_target_slope_relative_error": float(
                (
                    (target - gradient_coordinates).norm(dim=1)
                    / gradient_coordinates.norm(dim=1).clamp_min(1e-10)
                ).mean()
            ),
        }
        for suffix, coeff in (
            ("free", target),
            ("guarded", project_away(target, measured_guard)),
        ):
            direction = (axes @ coeff[:, :, None]).squeeze(-1)
            candidates[f"forward_{name}_{suffix}"] = (direction, (axes, jacobian))
    outcomes = {}
    live_edit = None
    for name, (direction, response) in candidates.items():
        edit = aimed(direction, tape, budget)
        norms = edit.norm(dim=1)
        assert torch.allclose(norms, budget * x.norm(dim=1), atol=1e-8, rtol=1e-10)
        after = read(edit)
        delta = after - base
        protected_change = delta[:, 1 : 1 + PROTECTED].square().mean(dim=1).sqrt()
        # Additional tokens were excluded from the three null-space constraints.
        # Center their shifts to ignore a common logit offset.
        changed_anchors = delta[:, 1 + PROTECTED :]
        centered = changed_anchors - changed_anchors.mean(dim=1, keepdim=True)
        held_change = centered.square().mean(dim=1).sqrt()
        result = {
            "scores": after[:, 0],
            "protected_rms": protected_change,
            "audit_rms": held_change,
        }
        if response is not None:
            axes, response_matrix = response
            coordinates = axes.transpose(-1, -2) @ edit[:, :, None]
            local = (response_matrix @ coordinates).squeeze(-1)
            result["target_prediction_error"] = (local[:, 0] - delta[:, 0]).abs()
            result["protected_prediction_rms"] = (
                local[:, 1 : 1 + PROTECTED].square().mean(dim=1).sqrt()
            )
        outcomes[name] = result
        if name == "forward_trained_guarded":
            live_edit = edit
    assert live_edit is not None
    return base[:, 0], outcomes, diagnostics, live_edit


def evaluate_model(alias, source):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    layer = source["layer"]
    budget = 0.5 * source["relative_norm_budget"]
    training = batch_tapes(probe, quartets("train", probe.tokenizer), layer)
    bases, singular = training_directions(training)
    generator = torch.Generator().manual_seed(35403)
    random = torch.randn(bases.shape, dtype=bases.dtype, generator=generator)
    tokens = token_ids(probe, ANCHORS)
    assert len(tokens) == 16
    weights = probe.head[tokens].to(torch.float64)
    protected = protected_pairs(weights)
    audit = weights[2 * PROTECTED :]
    testing = quartets("test", probe.tokenizer)
    baseline, guidance, guards = [], [], []
    results = {}
    for tape in batch_tapes(probe, testing, layer):
        x = tape.last_states
        nominal = unit(norm_adjoint(tape.norm, x, tape.readout))

        def read(edit):
            return batch_read(tape, audit, protected, edit)

        clean, scored, diagnostics, edit = collect_predictions(
            tape, read, budget, nominal, bases, random, protected
        )
        baseline.append(clean)
        guidance.append(diagnostics)
        guards.append(edit)
        for name, fields in scored.items():
            results.setdefault(name, []).append(fields)
    clean = torch.cat(baseline)
    assert clean.tolist() == source["clean_scores"]
    summary = {}
    for name, batches in results.items():
        row = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
        summary[name] = {
            **causal_scores(clean, row["scores"]),
            **{
                f"mean_{key}": float(values.mean())
                for key, values in row.items()
                if key != "scores"
            },
            "scores": row["scores"].tolist(),
        }
    live, _ = probe.run(*testing, edit_layer=layer, edits=torch.cat(guards))
    expected = torch.tensor(
        summary["forward_trained_guarded"]["scores"], dtype=torch.float64
    )
    assert torch.equal(live, expected)
    return {
        "revision": probe.revision,
        "relative_budget": budget,
        "block": layer,
        "test_rows": len(clean),
        "clean_scores": clean.tolist(),
        "full_hook_guarded_match": True,
        "anchor_ids": tokens,
        "training_basis_singular_values": singular.tolist(),
        "local_response_diagnostics": guidance,
        "results": summary,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    earlier = json.loads(ADJOINT.read_text(encoding="utf-8"))["models"]
    report = {
        "format": "visuaml-local-binding-forward-probes-v1",
        "dimensions": DIMENSION,
        "protected_contrasts": PROTECTED,
        "symmetric_forwards_per_basis": 2 * DIMENSION,
        "models": {},
    }
    for name in MODELS:
        model = evaluate_model(name, earlier[name])
        report["models"][name] = model
        print(
            name,
            {
                arm: (
                    row["changed_correct_original_to_donor"],
                    round(row["mean_protected_rms"], 5),
                    round(row["mean_audit_rms"], 5),
                )
                for arm, row in model["results"].items()
            },
            flush=True,
        )
    if args.write:
        OUT.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    if args.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced both forward-probe experiments.")


if __name__ == "__main__":
    main()
