"""Compare clean and path-centered quadrature for real Qwen gate composition."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from math import sqrt
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_edit_composition import local_edit, suppress_destination
from evaluate_local_qwen_gate_transport import capture, margin_and_anchors
from evaluate_local_qwen_three_gate import (
    A,
    B,
    C,
    OUT as THREE,
    destination_tape,
    estimate,
    gate_product,
    live,
    prefix,
    rectangle,
)

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-gate-quadrature.json"
)
SCALES = (0.25, 0.5, 0.75)
NODES = (0.5 - 1 / (2 * sqrt(3)), 0.5 + 1 / (2 * sqrt(3)))


def linear_at(product, point, direction):
    return torch.func.jvp(product, (point,), (direction,))[1].to(torch.float64)


def mixed_at(product, point, u, v):
    def along(x):
        return torch.func.jvp(product, (x,), (u,))[1]

    return torch.func.jvp(along, (point,), (v,))[1].to(torch.float64)


def integrate(product, directions, nodes):
    """Product mixed difference from a rectangle and its non-additive corner."""
    x0, u, v, w = directions
    upper = x0 + u + v
    edge = sum(linear_at(product, upper + a * w, w) for a in nodes) / len(nodes)
    rect = (
        sum(mixed_at(product, x0 + a * u + b * v, u, v) for a in nodes for b in nodes)
        / len(nodes) ** 2
    )
    return edge, rect


@torch.no_grad()
def evaluate_batch(tape, channels, t, anchor_head):
    parents = prefix(tape, *channels[:2], t)
    model_c = destination_tape(tape, 1, parents[-1].hidden)
    block = tape.suffix.records[1][0]
    locations = tape.final_rows
    edited = [suppress_destination(block, model_c, p, channels[-1], t) for p in parents]
    increments = [
        e[locations].to(torch.float64) - p.hidden[locations].to(torch.float64)
        for e, p in zip(edited, parents, strict=True)
    ]

    def read(hidden):
        margin, audit = margin_and_anchors(
            replace(tape.suffix, hidden=hidden, records=()), anchor_head
        )
        audit = audit - audit.mean(dim=-1, keepdim=True)
        return torch.column_stack((margin, audit))

    baseline = torch.stack([read(p.hidden) for p in parents])
    target = torch.stack([read(e) for e in edited])
    assert torch.equal(baseline[0, :, 0], tape.clean)
    controlled = target - baseline
    score_pairwise = baseline[3] + controlled[1] + controlled[2] - controlled[0]
    residual_pairwise = increments[1] + increments[2] - increments[0]
    hidden_true = increments[3] - residual_pairwise
    inputs = tuple(p.residual[locations] for p in parents)
    product = gate_product(block, channels[-1])
    directions = rectangle(inputs)
    weights = block.mlp.down_proj.weight[:, channels[-1]].to(torch.float64).T
    edge, overlap = integrate(product, directions, (0.5,))
    exact_selected = (
        product(inputs[3]).to(torch.float64)
        - product(inputs[2]).to(torch.float64)
        - product(inputs[1]).to(torch.float64)
        + product(inputs[0]).to(torch.float64)
    )
    e2, h2 = integrate(product, directions, NODES)
    clean_j, clean_h = estimate(block, channels[-1], inputs)
    possibilities = {
        "clean_derivatives": -t * t * (clean_j + clean_h),
        "centered_midpoint": -t * t * ((edge + overlap) @ weights),
        "centered_gauss": -t * t * ((e2 + h2) @ weights),
        "selected_forward": -t * t * (exact_selected @ weights),
    }
    predictions = {
        name: read(local_edit(tape, parents[3].hidden, residual_pairwise + delta))
        for name, delta in possibilities.items()
    }
    return {
        "score_target": target[3, :, 0],
        "relative_to_pairwise": target[3] - score_pairwise,
        "local_reference_norm": hidden_true.norm(dim=1),
        "predictions": predictions,
        "errors": {k: value - target[3] for k, value in predictions.items()},
        "hidden_errors": {
            k: (value - hidden_true).norm(dim=1) for k, value in possibilities.items()
        },
    }


def summarize(t, batches):
    target = torch.cat([d["score_target"] for d in batches])
    baseline = torch.cat([d["relative_to_pairwise"] for d in batches])
    ref = rms(torch.cat([d["local_reference_norm"] for d in batches]))
    score_rms = rms(baseline[:, 0])
    audit_rms = baseline[:, 1:].square().mean().sqrt()
    metrics = {}
    for method in batches[0]["predictions"]:
        errors = torch.cat([d["errors"][method] for d in batches])
        local = torch.cat([d["hidden_errors"][method] for d in batches])
        scores = torch.cat([d["predictions"][method][:, 0] for d in batches])
        metrics[method] = {
            "name_error_fraction": float(rms(errors[:, 0]) / score_rms),
            "anchor_error_fraction": float(
                errors[:, 1:].square().mean().sqrt() / audit_rms
            ),
            "local_error_fraction": float(rms(local) / ref),
            "scores": scores.tolist(),
        }
    return {
        "t": t,
        "rows": len(target),
        "pairwise_error_rms": float(score_rms),
        "baseline_anchor_rms": float(audit_rms),
        "target": target.tolist(),
        "methods": metrics,
    }


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    source = json.loads(THREE.read_bytes())
    assert probe.revision == source["revision"]
    channels = tuple(torch.tensor(idx) for idx in source["channels"])
    anchor_head = probe.head[token_ids(probe, ANCHORS)].to(torch.float64)
    encoding, keys = quartets("test", probe.tokenizer)
    grouped = {t: [] for t in SCALES}
    for i in range(0, len(keys), BATCH):
        group = slice(i, i + BATCH)
        rows = slice_encoding(encoding, group)
        tape = capture(probe, rows, keys[group], A)
        for t in SCALES:
            batch = evaluate_batch(tape, channels, t, anchor_head)
            if t == SCALES[-1]:
                assert torch.equal(
                    live(probe, rows, keys[group], channels, t), batch["score_target"]
                )
            grouped[t].append(batch)
    trials = [summarize(t, batches) for t, batches in grouped.items()]
    for prior, current in zip(source["scales"], trials[:2], strict=True):
        assert prior["data"]["score_target"] == current["target"]
        assert (
            prior["estimates"]["local_jacobian_hessian"]["scores"]
            == current["methods"]["clean_derivatives"]["scores"]
        )
    return {
        "format": "visuaml-local-qwen-gate-quadrature-v1",
        "revision": probe.revision,
        "blocks": [A, B, C],
        "full_hook_strong_match": True,
        "known_scales_replayed": True,
        "trials": trials,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    r = evaluate()
    text = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(text, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(text) == json.loads(OUT.read_bytes())
        print("Reproduced centered Qwen derivative integration.")
    for row in r["trials"]:
        print(
            row["t"],
            row["pairwise_error_rms"],
            {
                k: {a: round(b, 7) for a, b in v.items() if a != "scores"}
                for k, v in row["methods"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
