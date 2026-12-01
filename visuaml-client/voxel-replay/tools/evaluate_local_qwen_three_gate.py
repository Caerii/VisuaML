"""Check three-gate interactions and local second-order prediction in Qwen."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gated_model_transfer import change
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_edit_composition import (
    A,
    B,
    OUT as PAIR,
    local_edit,
    run_destination,
    suppress_destination,
)
from evaluate_local_qwen_gate_transport import capture, margin_and_anchors

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-three-gate.json"
C = 23
T = (0.25, 0.5)
WIDTH = 64
# Ordered by A bit, then B bit. Keep the order independent of channel selection.
ARMS = ((False, False), (False, True), (True, False), (True, True))


def destination_tape(tape, level, states):
    return replace(
        tape,
        suffix=replace(tape.suffix, hidden=states, records=tape.suffix.records[level:]),
    )


def towards(tape, channels, scale):
    mask = torch.zeros(tape.product.shape[-1], dtype=torch.bool)
    mask[channels] = True
    return tape.replace_columns(mask, 1 + scale, 1 - scale)[-1].hidden


def prefix(tape, channels_a, channels_b, scale):
    first = (tape.suffix.hidden, towards(tape, channels_a, scale))
    block_b = tape.suffix.records[0][0]
    saved_b = [run_destination(tape, x) for x in first]
    states = []
    for a, b in ARMS:
        branch = saved_b[int(a)]
        latest = (
            suppress_destination(block_b, tape, branch, channels_b, scale)
            if b
            else branch.hidden
        )
        states.append(run_destination(destination_tape(tape, 1, latest), latest))
    return states


@torch.no_grad()
def pick_last(probe):
    encoding, keys = quartets("train", probe.tokenizer)
    group = slice(0, 4)
    tape = capture(probe, slice_encoding(encoding, group), keys[group], A)
    mid = run_destination(tape, tape.suffix.hidden)
    end = run_destination(destination_tape(tape, 1, mid.hidden), mid.hidden)
    block = tape.suffix.records[1][0]
    loc = tape.final_rows
    product = (end.gate[loc] * end.up[loc]).to(torch.float64)
    scores = product.abs().mean(dim=0) * block.mlp.down_proj.weight.to(
        torch.float64
    ).norm(dim=0)
    return torch.argsort(scores, descending=True, stable=True)[:WIDTH]


def rectangle(inputs):
    x0, xb, xa, xab = inputs
    u, v = xa - x0, xb - x0
    mixed_input = (
        xab.to(torch.float64)
        - xa.to(torch.float64)
        - xb.to(torch.float64)
        + x0.to(torch.float64)
    ).to(x0.dtype)
    return x0, u, v, mixed_input


def gate_product(block, channels):
    gate = block.mlp.gate_proj.weight[channels]
    up = block.mlp.up_proj.weight[channels]

    def product(x):
        x = block.post_attention_layernorm(x)
        gated = F.linear(x, gate)
        # The fused SiLU backward kernel lacks forward-over-forward AD.
        return (gated * torch.sigmoid(gated)) * F.linear(x, up)

    return product


@torch.no_grad()
def estimate(block, channels, inputs):
    x0, u, v, mixed_input = rectangle(inputs)
    product = gate_product(block, channels)

    def along_upstream(x):
        return torch.func.jvp(product, (x,), (u,))[1]

    _, linear = torch.func.jvp(product, (x0,), (mixed_input,))
    _, bilinear = torch.func.jvp(along_upstream, (x0,), (v,))
    weights = block.mlp.down_proj.weight[:, channels].to(torch.float64).T
    return linear.to(torch.float64) @ weights, bilinear.to(torch.float64) @ weights


def evaluate_scale(tape, channels, t, anchor_head):
    parents = prefix(tape, *channels[:2], t)
    c_tape = destination_tape(tape, 1, parents[-1].hidden)
    block = tape.suffix.records[1][0]
    loc = tape.final_rows
    edited = [suppress_destination(block, c_tape, p, channels[-1], t) for p in parents]
    exact = [
        e[loc].to(torch.float64) - p.hidden[loc].to(torch.float64)
        for p, e in zip(parents, edited, strict=True)
    ]

    def read(x):
        margin, audit = margin_and_anchors(
            replace(tape.suffix, hidden=x, records=()), anchor_head
        )
        return torch.column_stack((margin, audit - audit.mean(dim=1, keepdim=True)))

    def system(matrix):
        return matrix[3] - matrix[2] - matrix[1] + matrix[0]

    before = torch.stack([read(p.hidden) for p in parents])
    after = torch.stack([read(x) for x in edited])
    assert torch.equal(before[0, :, 0], tape.clean)
    change_real = after - before
    triple = system(change_real)
    frozen = (
        torch.stack([read(local_edit(tape, p.hidden, exact[0])) for p in parents])
        - before
    )
    tail = system(frozen)
    pair_residual = exact[2] + exact[1] - exact[0]
    true_local = exact[3] - pair_residual
    j, h = estimate(block, channels[-1], [p.residual[loc] for p in parents])
    j, h = -t * t * j, -t * t * h
    pair_score = before[3] + change_real[2] + change_real[1] - change_real[0]
    predictions = {
        "pairwise_scores": pair_score,
        "pairwise_residual": read(local_edit(tape, parents[3].hidden, pair_residual)),
        "local_jacobian": read(local_edit(tape, parents[3].hidden, pair_residual + j)),
        "local_hessian": read(local_edit(tape, parents[3].hidden, pair_residual + h)),
        "local_jacobian_hessian": read(
            local_edit(tape, parents[3].hidden, pair_residual + j + h)
        ),
    }
    return {
        "score_target": after[3, :, 0],
        "triple": triple[:, 0],
        "tail": tail[:, 0],
        "gate_context": (triple - tail)[:, 0],
        "relative_local_jacobian_error": (true_local - j).norm(dim=1),
        "relative_local_hessian_error": (true_local - h).norm(dim=1),
        "relative_local_combined_error": (true_local - j - h).norm(dim=1),
        "local_interaction_norm": true_local.norm(dim=1),
        "predictions": predictions,
        "difference_from_target": {
            name: prediction - after[3] for name, prediction in predictions.items()
        },
    }


@torch.no_grad()
def live(probe, rows, keys, channels, t):
    loc = torch.arange(len(keys)), rows["attention_mask"].sum(dim=1) - 1

    def rescale(indices, multiplier):
        def hook(_, _args, output):
            return change(output, loc, indices, multiplier)

        return hook

    with ExitStack() as scope:
        for layer, indices in zip((A, B, C), channels, strict=True):
            mlp = probe.blocks[layer].mlp
            for port, amount in ((mlp.act_fn, 1 + t), (mlp.up_proj, 1 - t)):
                h = port.register_forward_hook(rescale(indices, amount))
                scope.callback(h.remove)
        features = probe.model(**rows, use_cache=False).last_hidden_state[loc]
    return (
        features.to(torch.float64) * (probe.head[keys[:, 0]] - probe.head[keys[:, 1]])
    ).sum(-1)


def summarize(scale, batches):
    names = batches[0]["predictions"]
    data = {
        key: torch.cat([row[key] for row in batches])
        for key in batches[0]
        if key not in ("predictions", "difference_from_target")
    }
    e = rms(data["triple"])
    norm = rms(data["local_interaction_norm"])
    estimates = {}
    for name in names:
        errors = torch.cat([batch["difference_from_target"][name] for batch in batches])
        estimates[name] = {
            "name_error_fraction": float(rms(errors[:, 0]) / e),
            "anchor_error_rms": float(errors[:, 1:].square().mean().sqrt()),
            "scores": torch.cat(
                [batch["predictions"][name][:, 0] for batch in batches]
            ).tolist(),
        }
    return {
        "scale": scale,
        "rows": len(data["triple"]),
        "triple_rms": float(e),
        "tail_rms": float(rms(data["tail"])),
        "gate_context_rms": float(rms(data["gate_context"])),
        "local_errors": {
            "jacobian": float(rms(data["relative_local_jacobian_error"]) / norm),
            "hessian": float(rms(data["relative_local_hessian_error"]) / norm),
            "combined": float(rms(data["relative_local_combined_error"]) / norm),
        },
        "estimates": estimates,
        "data": {key: value.tolist() for key, value in data.items()},
    }


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    frozen = json.loads(PAIR.read_bytes())
    assert frozen["revision"] == probe.revision
    channels = tuple(
        torch.tensor(frozen[key]) for key in ("channels_a", "channels_b")
    ) + (pick_last(probe),)
    encoding, keys = quartets("test", probe.tokenizer)
    head = probe.head[token_ids(probe, ANCHORS)].to(torch.float64)
    samples = {t: [] for t in T}
    for start in range(0, len(keys), BATCH):
        group = slice(start, start + BATCH)
        rows = slice_encoding(encoding, group)
        tape = capture(probe, rows, keys[group], A)
        for t in T:
            with torch.no_grad():
                result = evaluate_scale(tape, channels, t, head)
            if t == T[-1]:
                assert torch.equal(
                    live(probe, rows, keys[group], channels, t), result["score_target"]
                )
            samples[t].append(result)
    return {
        "format": "visuaml-local-qwen-three-gate-v1",
        "revision": probe.revision,
        "blocks": [A, B, C],
        "channels": [c.tolist() for c in channels],
        "full_hook_match": True,
        "scales": [summarize(t, rows) for t, rows in samples.items()],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    r = evaluate()
    encoded = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print("Reproduced three-gate joint responses and local corrections.")
    for row in r["scales"]:
        print(
            {k: v for k, v in row.items() if k not in ("data", "estimates")},
            {a: b["name_error_fraction"] for a, b in row["estimates"].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
