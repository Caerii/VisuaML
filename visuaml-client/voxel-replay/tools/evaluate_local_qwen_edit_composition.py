"""Separate cross-layer gate changes from nonlinear readout in local Qwen."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gated_model_transfer import change, memo
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_gate_transport import (
    OUT as SOURCE,
    capture,
    margin_and_anchors,
)
from evaluate_local_qwen_mlp_midpoint import OUT as DESTINATION

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-qwen-edit-composition.json"
)
A, B = 21, 22
SCALES = (0.25, 0.5)


@dataclass(frozen=True)
class Destination:
    hidden: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor


@torch.no_grad()
def run_destination(tape, states):
    block, args, kwargs = tape.suffix.records[0]
    captured = {}
    with ExitStack() as scope:
        hooks = (
            block.post_attention_layernorm.register_forward_pre_hook(
                memo(captured, "residual", True)
            ),
            block.mlp.act_fn.register_forward_hook(memo(captured, "gate")),
            block.mlp.up_proj.register_forward_hook(memo(captured, "up")),
        )
        for hook in hooks:
            scope.callback(hook.remove)
        hidden = block(states, *args, **kwargs)
    if isinstance(hidden, tuple):
        hidden = hidden[0]
    exact = captured["residual"] + block.mlp.down_proj(
        captured["gate"] * captured["up"]
    )
    assert torch.equal(exact, hidden)
    return Destination(hidden, **captured)


@torch.no_grad()
def suppress_destination(block, tape, captured, channels, amplitude):
    loc = tape.final_rows
    a = change(captured.gate, loc, channels, 1 + amplitude)
    b = change(captured.up, loc, channels, 1 - amplitude)
    staged = captured.hidden.clone()
    edited = captured.residual + block.mlp.down_proj(a * b)
    staged[loc] = edited[loc]
    return staged


def suffix_at(tape, states):
    return replace(tape.suffix, hidden=states, records=tape.suffix.records[1:])


def local_edit(tape, states, delta):
    edited = states.clone()
    loc = tape.final_rows
    edited[loc] = (states[loc].to(torch.float64) + delta).to(states.dtype)
    return edited


@torch.no_grad()
def product_jvp(block, source_before, source_after, channels):
    gate = block.mlp.gate_proj
    up = block.mlp.up_proj

    def selected_product(x):
        norm = block.post_attention_layernorm(x)
        a = block.mlp.act_fn(F.linear(norm, gate.weight[channels]))
        b = F.linear(norm, up.weight[channels])
        return a * b

    _, derivative = torch.func.jvp(
        selected_product, (source_before,), (source_after - source_before,)
    )
    return (
        derivative.to(torch.float64)
        @ block.mlp.down_proj.weight[:, channels].to(torch.float64).T
    )


def evaluate_batch(tape, a_channels, b_channels, anchor_head):
    block = tape.suffix.records[0][0]
    loc = tape.final_rows
    a_mask = torch.zeros(tape.product.shape[-1], dtype=torch.bool)
    a_mask[a_channels] = True
    original = run_destination(tape, tape.suffix.hidden)
    base = suffix_at(tape, original.hidden).score()
    assert torch.equal(base, tape.clean)
    result = {}
    for t in SCALES:
        _, _, first = tape.replace_columns(a_mask, 1 + t, 1 - t)
        after_a = run_destination(tape, first.hidden)
        after_b = suppress_destination(block, tape, original, b_channels, t)
        joint = suppress_destination(block, tape, after_a, b_channels, t)
        d_clean = after_b[loc].to(torch.float64) - original.hidden[loc].to(
            torch.float64
        )
        d_after = joint[loc].to(torch.float64) - after_a.hidden[loc].to(torch.float64)
        predicted_reroute = (
            -t
            * t
            * product_jvp(
                block, original.residual[loc], after_a.residual[loc], b_channels
            )
        )
        frozen = local_edit(tape, after_a.hidden, d_clean)
        predicted_joint = local_edit(tape, frozen, predicted_reroute)
        compensated = local_edit(tape, joint, -predicted_reroute)
        scale = (predicted_reroute * d_clean).sum(
            dim=1, keepdim=True
        ) / d_clean.square().sum(dim=1, keepdim=True).clamp_min(1e-16)
        gain = local_edit(tape, frozen, scale * d_clean)
        score_a = suffix_at(tape, after_a.hidden).score()
        score_b = suffix_at(tape, after_b).score()
        score_joint, anchor_joint = margin_and_anchors(
            suffix_at(tape, joint), anchor_head
        )
        score_frozen, anchor_frozen = margin_and_anchors(
            suffix_at(tape, frozen), anchor_head
        )
        score_predicted, anchor_predicted = margin_and_anchors(
            suffix_at(tape, predicted_joint), anchor_head
        )
        score_compensated, anchor_compensated = margin_and_anchors(
            suffix_at(tape, compensated), anchor_head
        )
        score_gain, anchor_gain = margin_and_anchors(suffix_at(tape, gain), anchor_head)

        def centered(a, b):
            gap = a - b
            return gap - gap.mean(dim=1, keepdim=True)

        exact_reroute = d_after - d_clean
        tail = score_frozen - score_a - score_b + base
        interaction = score_joint - score_a - score_b + base
        reroute = score_joint - score_frozen
        torch.testing.assert_close(interaction, tail + reroute, atol=1e-12, rtol=0)
        result[t] = {
            "clean": base,
            "a": score_a,
            "b": score_b,
            "joint": score_joint,
            "frozen": score_frozen,
            "predicted": score_predicted,
            "gain_only": score_gain,
            "compensated": score_compensated,
            "interaction": interaction,
            "gate_rerouting": reroute,
            "tail_interaction": tail,
            "anchor_reroute": centered(anchor_joint, anchor_frozen),
            "anchor_jvp_residual": centered(anchor_joint, anchor_predicted),
            "anchor_gain_residual": centered(anchor_joint, anchor_gain),
            "anchor_compensated_residual": centered(anchor_compensated, anchor_frozen),
            "local_exact_norm": exact_reroute.norm(dim=1),
            "local_prediction_error_norm": (exact_reroute - predicted_reroute).norm(
                dim=1
            ),
        }
    return result


@torch.no_grad()
def live(probe, rows, keys, a_channels, b_channels, amplitude):
    loc = torch.arange(len(keys)), rows["attention_mask"].sum(dim=1) - 1

    def arm(channels, multiplier):
        def apply(_, _args, output):
            return change(output, loc, channels, multiplier)

        return apply

    with ExitStack() as scope:
        for layer, channels in ((A, a_channels), (B, b_channels)):
            block = probe.blocks[layer]
            for module, value in (
                (block.mlp.act_fn, 1 + amplitude),
                (block.mlp.up_proj, 1 - amplitude),
            ):
                handle = module.register_forward_hook(arm(channels, value))
                scope.callback(handle.remove)
        hidden = probe.model(**rows, use_cache=False).last_hidden_state
    direction = probe.head[keys[:, 0]] - probe.head[keys[:, 1]]
    return (hidden[loc].to(torch.float64) * direction).sum(-1)


def summarize(t, batches):
    data = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
    score = data["joint"]
    additive = data["a"] + data["b"] - data["clean"]
    audit = {}
    for name in ("reroute", "jvp_residual", "gain_residual", "compensated_residual"):
        value = data.pop(f"anchor_{name}")
        audit[name] = float(value.square().mean().sqrt())
    interaction = data["interaction"]
    scale = rms(interaction)
    return {
        "scale": t,
        "held_out_rows": len(score),
        "interaction_rms": float(scale),
        "joint_change_rms": float(rms(data["joint"] - data["clean"])),
        "gate_rerouting_rms": float(rms(data["gate_rerouting"])),
        "tail_interaction_rms": float(rms(data["tail_interaction"])),
        "frozen_edit_error_fraction": float(rms(data["frozen"] - score) / scale),
        "gain_only_error_fraction": float(rms(data["gain_only"] - score) / scale),
        "jvp_error_fraction": float(rms(data["predicted"] - score) / scale),
        "compensated_reroute_fraction": float(
            rms(data["compensated"] - data["frozen"]) / rms(data["gate_rerouting"])
        ),
        "compensated_additive_fraction": float(
            rms(data["compensated"] - additive) / scale
        ),
        "local_relative_error": float(
            rms(data["local_prediction_error_norm"]) / rms(data["local_exact_norm"])
        ),
        "anchor_audit": audit,
        "data": {key: value.tolist() for key, value in data.items()},
    }


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    known_a = json.loads(SOURCE.read_bytes())
    known_b = json.loads(DESTINATION.read_bytes())
    assert probe.revision == known_a["revision"] == known_b["revision"]
    a_channels = torch.tensor(
        next(
            r["selected_channels"]["score_selected"]
            for r in known_a["layers"]
            if r["layer"] == A
        )
    )
    b_channels = torch.tensor(known_b["selected_part_matches"]["score_selected"])
    anchor_ids = token_ids(probe, ANCHORS)
    anchor_head = probe.head[anchor_ids].to(torch.float64)
    encoding, keys = quartets("test", probe.tokenizer)
    measured = {t: [] for t in SCALES}
    for i in range(0, len(keys), BATCH):
        group = slice(i, i + BATCH)
        rows = slice_encoding(encoding, group)
        tape = capture(probe, rows, keys[group], A)
        results = evaluate_batch(tape, a_channels, b_channels, anchor_head)
        assert torch.equal(
            results[SCALES[-1]]["joint"],
            live(probe, rows, keys[group], a_channels, b_channels, SCALES[-1]),
        )
        for t, row in results.items():
            measured[t].append(row)
    return {
        "format": "visuaml-local-qwen-edit-composition-v1",
        "revision": probe.revision,
        "blocks": [A, B],
        "channels_a": a_channels.tolist(),
        "channels_b": b_channels.tolist(),
        "full_hook_match": True,
        "anchor_token_ids": anchor_ids,
        "scales": [summarize(t, batches) for t, batches in measured.items()],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    receipt = evaluate()
    encoded = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print(
            "Reproduced gate composition, local JVP predictions, and live interventions."
        )
    for row in receipt["scales"]:
        print({k: v for k, v in row.items() if k != "data"}, flush=True)


if __name__ == "__main__":
    main()
