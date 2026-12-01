"""Measure when projected key moments replay a moving attention query."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
import json
from math import factorial
from pathlib import Path

import torch

from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gpt2_attention_composition import (
    BLOCKS,
    WIDTH,
    capture_attention,
    source_state,
)
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_token_relays import append_control
from residual_suffix import capture_suffix

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-gpt2-query-moments.json"
ORDERS = (0, 1, 2, 4, 6, 8)
STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0)


def compile_moments(probability, shift, values):
    # Softmax is unchanged by subtracting a common logit shift.
    shift = shift - (probability * shift).sum(-1, keepdim=True)
    power = probability
    mass, numerator = [power.sum(-1)], [(power[..., None] * values).sum(-2)]
    for degree in range(1, max(ORDERS) + 1):
        power = power * shift / degree
        mass.append(power.sum(-1))
        numerator.append((power[..., None] * values).sum(-2))
    radius = torch.where(probability > 0, shift.abs(), 0).amax(-1)
    value_norm = torch.where(probability > 0, values.norm(dim=-1), 0).amax(-1)
    tail = {
        degree: (probability * shift.abs().pow(degree + 1)).sum(-1) for degree in ORDERS
    }
    return mass, numerator, radius, value_norm, shift, tail


def predict(mass, values, strength, order):
    denominator, numerator = mass[order], values[order]
    for degree in reversed(range(order)):
        denominator = mass[degree] + strength * denominator
        numerator = values[degree] + strength * numerator
    assert torch.all(denominator > 0)
    return numerator / denominator[..., None], denominator


def capture_with_query(tape, hidden, loc, displacement, strength):
    attention = tape.records[0][0].attn

    def change_query(_, _args, out):
        edited = out.clone()
        edited[loc[0], loc[1], : attention.split_size] += strength * displacement
        return edited

    with ExitStack() as scope:
        hook = attention.c_attn.register_forward_hook(change_query)
        scope.callback(hook.remove)
        return capture_attention(tape, hidden)


@torch.no_grad()
def evaluate_batch(probe, rows, keys, marker, target, channels):
    rows, last, _, _ = append_control(rows, keys, marker)
    loc = torch.arange(len(keys)), last
    prefix, reference = capture_suffix(probe, rows, keys, target - 2)
    original, _ = source_state(prefix, loc, (last,), (0.0,), channels)
    edited, _ = source_state(prefix, loc, (last,), (0.9,), channels)
    tape = replace(prefix, hidden=original, records=prefix.records[1:])
    assert torch.equal(tape.score(), reference)
    block = tape.records[0][0]
    attention = block.attn
    head_dim, width = attention.head_dim, attention.split_size
    assert not attention.reorder_and_upcast_attn
    scale = head_dim**-0.5 if attention.scale_attn_weights else 1.0
    if attention.scale_attn_by_inverse_layer_idx:
        scale /= attention.layer_idx + 1
    projected, native, weights = capture_attention(tape, original)
    # Define the direction using an actual MLP intervention, then apply it only to Q.
    changed = attention.c_attn(block.ln_1(edited))[loc][:, :width]
    displacement = changed - projected[loc][:, :width]
    clean = native[loc].unflatten(-1, (-1, head_dim)).double()
    probability = weights[loc[0], :, loc[1]].double()
    probability /= probability.sum(dim=-1, keepdim=True)
    _, keys_all, vals = projected.split(width, dim=-1)
    keys_all, vals = (
        v.unflatten(-1, (-1, head_dim)).transpose(1, 2).double()
        for v in (keys_all, vals)
    )
    direction = displacement.unflatten(-1, (-1, head_dim)).double()
    shift = torch.einsum("bhd,bhsd->bhs", direction, keys_all) * scale
    mass, values, radius, value_norm, centered_shift, tail = compile_moments(
        probability, shift, vals
    )
    torch.testing.assert_close(values[0], clean, rtol=0, atol=3e-6)

    # The degree-one numerator is the derivative at zero, a weighted covariance.
    def dense(strength):
        weights = (probability.log() + strength * centered_shift).softmax(-1)
        return (weights[..., None] * vals).sum(-2)

    _, derivative = torch.func.jvp(
        dense,
        (torch.tensor(0.0, dtype=torch.float64),),
        (torch.tensor(1.0, dtype=torch.float64),),
    )
    torch.testing.assert_close(derivative, values[1], rtol=0, atol=1e-12)
    results = []
    for strength in STRENGTHS:
        changed, live, _ = capture_with_query(
            tape, original, loc, displacement, strength
        )
        assert torch.equal(changed[..., width:], projected[..., width:])
        actual = live[loc].reshape_as(clean).double()
        exact = dense(strength)
        fixture_error = (actual - exact).flatten(1).norm(dim=1)
        variation = (actual - clean).flatten(1).norm(dim=1)
        methods = {}
        for order in ORDERS:
            expected, denominator = predict(mass, values, strength, order)
            factor = 2 * value_norm * (strength * radius).exp()
            factor = (
                factor
                * abs(strength) ** (order + 1)
                / (denominator * factorial(order + 1))
            )
            uniform_bound = factor * radius.pow(order + 1)
            bound = factor * tail[order]
            dense_error = (expected - exact).norm(dim=-1)
            assert torch.all(dense_error <= bound + 2e-12)
            methods[order] = {
                "live_error": (expected - actual).flatten(1).norm(dim=1),
                "bound": bound,
                "uniform_bound": uniform_bound,
                "dense_error": dense_error,
            }
        results.append((variation, fixture_error, strength * radius, methods))
    return results


def evaluate():
    probe = Probe("gpt2")
    probe.model.requires_grad_(False)
    (marker,) = probe.tokenizer.encode(".", add_special_tokens=False)
    rows, keys = quartets("test", probe.tokenizer)
    blocks = {}
    for target in BLOCKS:
        weights = probe.blocks[target - 1].mlp.c_proj.weight.detach().double()
        channels = weights.norm(dim=1).argsort(descending=True, stable=True)[:WIDTH]
        batches = []
        for start in range(0, len(keys), BATCH):
            part = slice(start, start + BATCH)
            batches.append(
                evaluate_batch(
                    probe,
                    slice_encoding(rows, part),
                    keys[part],
                    marker,
                    target,
                    channels,
                )
            )
        trials = []
        for strength, group in zip(STRENGTHS, zip(*batches, strict=True), strict=True):
            change, dense, radii, methods = zip(*group, strict=True)
            baseline = rms(torch.cat(change))
            trials.append(
                {
                    "strength": strength,
                    "head_change_rms": float(baseline),
                    "dense_replay_relative_error": float(
                        rms(torch.cat(dense)) / baseline
                    ),
                    "max_centered_logit_shift": float(torch.cat(radii).max()),
                    "orders": {
                        str(order): {
                            "live_relative_error": float(
                                rms(
                                    torch.cat([m[order]["live_error"] for m in methods])
                                )
                                / baseline
                            ),
                            "max_per_head_dense_error": float(
                                torch.cat(
                                    [m[order]["dense_error"] for m in methods]
                                ).max()
                            ),
                            "max_per_head_tail_bound": float(
                                torch.cat([m[order]["bound"] for m in methods]).max()
                            ),
                            "max_per_head_uniform_bound": float(
                                torch.cat(
                                    [m[order]["uniform_bound"] for m in methods]
                                ).max()
                            ),
                        }
                        for order in ORDERS
                    },
                }
            )
        blocks[str(target)] = trials
        print(f"Completed GPT-2 block {target} on {len(keys)} prompts.", flush=True)
    return {
        "format": "visuaml-local-gpt2-query-moments-v1",
        "revision": probe.revision,
        "rows": len(keys),
        "blocks": blocks,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the query moments at both GPT-2 depths.")
    for depth, trials in result["blocks"].items():
        for trial in trials:
            print(
                depth,
                trial["strength"],
                {k: v["live_relative_error"] for k, v in trial["orders"].items()},
            )


if __name__ == "__main__":
    main()
