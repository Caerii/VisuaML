"""Measure causal token relays in a three-gate Qwen intervention."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gated_model_transfer import change, injected, source
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_edit_composition import run_destination, suppress_destination
from evaluate_local_qwen_gate_transport import margin_and_anchors
from evaluate_local_qwen_three_gate import A, B, C, OUT as THREE

from residual_suffix import ResidualSuffix

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-token-relays.json"
SCALE = 0.75
RELAYS = ("earlier", "clamp_22", "clamp_23", "clamp_both", "same_token", "future")


def append_control(rows, keys, marker):
    length = rows["attention_mask"].sum(dim=-1)
    batch = torch.arange(len(keys))
    last = length - 1
    original = rows["input_ids"]
    positions = torch.arange(original.shape[1])[None, :].expand_as(original)
    name_token = (original[..., None] == keys[:, None, :]).any(-1)
    repeated = torch.where(
        name_token & (positions < last[:, None]), positions, -1
    ).amax(dim=1)
    assert torch.all((repeated >= 0) & (repeated < last))
    new_ids = torch.cat((original, original[:, -1:]), dim=1)
    new_ids[batch, length] = marker
    new_mask = torch.cat(
        (rows["attention_mask"], torch.zeros((len(keys), 1), dtype=torch.long)), dim=1
    )
    new_mask[batch, length] = 1
    return {"input_ids": new_ids, "attention_mask": new_mask}, last, repeated, length


def source_edit(data, positions, channels):
    block, suffix, clean, old, tensors = data
    loc = old[0], positions
    return injected(
        (block, suffix, clean, loc, tensors), channels, 1 + SCALE, 1 - SCALE
    )


@torch.no_grad()
def advance(tape, position, states, clamp=None):
    """Optionally replace attention only at the score token, before its residual add."""
    block = tape.suffix.records[position][0]
    observed = []
    loc = tape.final_rows

    def listener(_, _args, pair):
        values, *rest = pair
        observed.append(values[loc].clone())
        if clamp is not None:
            edited = values.clone()
            edited[loc] = clamp
            return (edited, *rest)
        return None

    hook = block.self_attn.register_forward_hook(listener)
    try:
        scoped = replace(
            tape, suffix=replace(tape.suffix, records=tape.suffix.records[position:])
        )
        captured = run_destination(scoped, states)
    finally:
        hook.remove()
    assert len(observed) == 1
    return block, captured, observed[0]


def response(tape, baseline, gate_channels, anchor_head):
    # The score cut is after both later blocks, immediately before final norm.
    def read(states):
        suffix = replace(tape.suffix, hidden=states, records=())
        margin, audit = margin_and_anchors(suffix, anchor_head)
        return torch.column_stack((margin, audit - audit.mean(dim=-1, keepdim=True)))

    block, gate = baseline
    edited = suppress_destination(block, tape, gate, gate_channels, SCALE)
    return torch.stack((read(gate.hidden), read(edited)))


def trajectory(tape, hidden, channels, clamps):
    block_b, second, attn_b = advance(tape, 0, hidden, clamps[0])
    downstream = []
    for turned_on in (False, True):
        current = (
            suppress_destination(block_b, tape, second, channels[1], SCALE)
            if turned_on
            else second.hidden
        )
        downstream.append(advance(tape, 1, current, clamps[int(turned_on) + 1]))
    stages = [(block, captured) for block, captured, _ in downstream]
    observations = (attn_b, *(attention for _, _, attention in downstream))
    return stages, observations


@torch.no_grad()
def live(probe, rows, keys, channels, earlier, last):
    batch = torch.arange(len(keys))

    def scale(loc, indices, multiplier):
        def listener(_, _args, value):
            return change(value, loc, indices, multiplier)

        return listener

    with ExitStack() as scope:
        for layer, indices, positions in zip(
            (A, B, C), channels, (earlier, last, last), strict=True
        ):
            mlp = probe.blocks[layer].mlp
            for branch, amount in ((mlp.act_fn, 1 + SCALE), (mlp.up_proj, 1 - SCALE)):
                h = branch.register_forward_hook(
                    scale((batch, positions), indices, amount)
                )
                scope.callback(h.remove)
        result = probe.model(**rows, use_cache=False).last_hidden_state[batch, last]
    direction = probe.head[keys[:, 0]] - probe.head[keys[:, 1]]
    return (result.to(torch.float64) * direction).sum(-1)


@torch.no_grad()
def evaluate_batch(probe, rows, keys, marker, channels, anchor_head):
    rows, last, earlier, future = append_control(rows, keys, marker)
    capture = source(probe, rows, keys, A)
    tape = replace(capture[1], final=last)
    # Existing staged MLP helpers consume a tape with an explicit score row.
    sample = RelayTape(tape, (torch.arange(len(keys)), last))
    cold_states, cold_attention = trajectory(
        sample, tape.hidden, channels, (None, None, None)
    )
    no_edit = torch.stack(
        [response(sample, state, channels[2], anchor_head) for state in cold_states]
    )
    assert torch.equal(tape.score(), no_edit[0, 0, :, 0])
    plan = {
        "earlier": ("earlier", (None, None, None)),
        "clamp_22": ("earlier", (cold_attention[0], None, None)),
        "clamp_23": ("earlier", (None, *cold_attention[1:])),
        "clamp_both": ("earlier", cold_attention),
        "same_token": ("same_token", (None, None, None)),
        "future": ("future", (None, None, None)),
    }
    locations = {"earlier": earlier, "same_token": last, "future": future}
    edited = {
        name: source_edit(capture, coords, channels[0])
        for name, coords in locations.items()
    }
    outputs = {}
    for name, (source_name, clamps) in plan.items():
        staged, _ = trajectory(sample, edited[source_name], channels, clamps)
        after = torch.stack(
            [response(sample, state, channels[2], anchor_head) for state in staged]
        )
        change_a = after - no_edit
        triple = change_a[1, 1] - change_a[1, 0] - change_a[0, 1] + change_a[0, 0]
        outputs[name] = {
            "joint_score": after[1, 1, :, 0],
            "simple_name_effect": change_a[0, 0, :, 0],
            "triple_name_effect": triple[:, 0],
            "triple_anchor_effect": triple[:, 1:],
            "max_all_a_effect": change_a.abs().amax(dim=(0, 1, 3)),
        }
        if name in ("future", "clamp_both"):
            assert torch.equal(after, no_edit)
    reference = live(probe, rows, keys, channels, earlier, last)
    assert torch.equal(reference, outputs["earlier"]["joint_score"])
    return outputs, last - earlier


@dataclass(frozen=True)
class RelayTape:
    suffix: ResidualSuffix
    final_rows: tuple[torch.Tensor, torch.Tensor]


def summarize(arms):
    raw = {key: torch.cat([r[key] for r in arms]) for key in arms[0]}
    return {
        "rows": len(raw["joint_score"]),
        "simple_name_rms": float(rms(raw["simple_name_effect"])),
        "triple_name_rms": float(rms(raw["triple_name_effect"])),
        "triple_anchor_rms": float(raw["triple_anchor_effect"].square().mean().sqrt()),
        "max_all_a_effect": float(raw["max_all_a_effect"].max()),
        "joint_score": raw["joint_score"].tolist(),
        "simple_name_effect": raw["simple_name_effect"].tolist(),
        "triple_name_effect": raw["triple_name_effect"].tolist(),
    }


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    known = json.loads(THREE.read_bytes())
    assert known["revision"] == probe.revision
    channels = [torch.tensor(group) for group in known["channels"]]
    encoding, keys = quartets("test", probe.tokenizer)
    marker = probe.tokenizer.encode(".", add_special_tokens=False)
    assert len(marker) == 1
    anchor_head = probe.head[token_ids(probe, ANCHORS)].to(torch.float64)
    all_arms = {name: [] for name in RELAYS}
    distances = []
    for i in range(0, len(keys), BATCH):
        group = slice(i, i + BATCH)
        result, gap = evaluate_batch(
            probe,
            slice_encoding(encoding, group),
            keys[group],
            marker[0],
            channels,
            anchor_head,
        )
        for name, row in result.items():
            all_arms[name].append(row)
        distances.extend(gap.tolist())
    return {
        "format": "visuaml-local-qwen-token-relays-v1",
        "revision": probe.revision,
        "blocks": [A, B, C],
        "scale": SCALE,
        "full_model_match": True,
        "distances": distances,
        "arms": {key: summarize(value) for key, value in all_arms.items()},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    r = evaluate()
    encoded = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print("Reproduced causal token relays and both exact no-effect controls.")
    for mode, row in r["arms"].items():
        print(
            mode,
            {key: value for key, value in row.items() if not isinstance(value, list)},
            flush=True,
        )


if __name__ == "__main__":
    main()
