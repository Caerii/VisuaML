"""Test shared attention normalization in two pretrained GPT-2 blocks."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_qwen_attention_composition import (
    STRENGTHS,
    compose,
    prepare_mixture,
    summarize,
)
from evaluate_local_qwen_gate_transport import margin_and_anchors
from evaluate_local_qwen_one_token_attention import Relay
from evaluate_local_qwen_token_relays import append_control
from residual_suffix import capture_suffix

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-gpt2-attention-composition.json"
)
BLOCKS = (7, 11)
WIDTH = 64


def centered(x):
    return x - x.mean(dim=-1, keepdim=True)


def compile_sources(
    hidden, projected, probabilities, outputs, block, positions, directions, loc
):
    attention, norm = block.attn, block.ln_1
    head_dim = attention.head_dim
    scale = head_dim**-0.5 if attention.scale_attn_weights else 1.0
    if attention.scale_attn_by_inverse_layer_idx:
        scale /= attention.layer_idx + 1
    query, key, value = projected.split(attention.split_size, dim=-1)
    query = query[loc].unflatten(-1, (-1, head_dim)).double()
    packed_weights = attention.c_attn.weight.double()
    effective_bias = (
        norm.bias.double() @ packed_weights + attention.c_attn.bias.double()
    )
    bias_k, bias_v = effective_bias.split(attention.split_size)[1:]
    weight_k, weight_v = packed_weights.split(attention.split_size, dim=-1)[1:]
    bias_v = bias_v.unflatten(-1, (-1, head_dim))
    clean = outputs[loc].reshape_as(query).double()
    relays = []
    for index, direction in zip(positions, directions, strict=True):
        at = loc[0], index
        x, d = centered(hidden[at].double()), centered(direction)
        variance = x.square().mean(-1, keepdim=True) + norm.eps
        sigma = variance.sqrt()
        weighted = d * norm.weight.double()
        shape = (-1, head_dim)
        key_num = ((key[at].double() - bias_k) * sigma).unflatten(-1, shape)
        val_num = ((value[at].double() - bias_v.flatten()) * sigma).unflatten(-1, shape)
        key_dir = (weighted @ weight_k).unflatten(-1, shape)
        val_dir = (weighted @ weight_v).unflatten(-1, shape)
        p = probabilities[loc[0], :, loc[1], index].double()
        assert torch.all((p > 0) & (p < 0.999))
        other = (clean - p[..., None] * value[at].unflatten(-1, shape).double()) / (
            1 - p[..., None]
        )
        relays.append(
            Relay(
                (
                    variance,
                    -2 * (x * d).mean(-1, keepdim=True),
                    d.square().mean(-1, keepdim=True),
                ),
                (query * key_num).sum(-1) * scale,
                (query * key_dir).sum(-1) * scale,
                bias_v,
                val_num,
                val_dir,
                p,
                other,
            )
        )
    return relays, clean


def source_state(tape, loc, positions, strengths, channels):
    block, args, kwargs = tape.records[0]
    observed = []

    def select(_, inputs):
        act = inputs[0]
        observed.append(act)
        edited = act.clone()
        for pos, t in zip(positions, strengths, strict=True):
            edited[loc[0][:, None], pos[:, None], channels] *= 1 - t * t
        return (edited,)

    hook = block.mlp.c_proj.register_forward_pre_hook(select)
    try:
        hidden = block(tape.hidden, *args, **kwargs)
    finally:
        hook.remove()
    assert len(observed) == 1
    return hidden[0] if isinstance(hidden, tuple) else hidden, observed[0]


def capture_attention(tape, hidden):
    block, args, kwargs = tape.records[0]
    saved = {}

    def store(name, before=False):
        def hook(_, args, out=None):
            saved[name] = args[0] if before else out

        return hook

    with ExitStack() as scope:
        hooks = (
            block.attn.c_attn.register_forward_hook(store("projected")),
            block.attn.c_proj.register_forward_pre_hook(store("output", True)),
            block.attn.register_forward_hook(store("attention")),
        )
        for hook in hooks:
            scope.callback(hook.remove)
        block(hidden, *args, **kwargs)
    return saved["projected"], saved["output"], saved["attention"][1]


def score(tape, states, anchors, loc, replacement=None):
    block = tape.records[0][0]

    def substitute(_, args):
        value = args[0].clone()
        value[loc] = replacement.flatten(1).to(value.dtype)
        return (value,)

    with ExitStack() as scope:
        if replacement is not None:
            hook = block.attn.c_proj.register_forward_pre_hook(substitute)
            scope.callback(hook.remove)
        margin, audit = margin_and_anchors(replace(tape, hidden=states), anchors)
    return torch.column_stack((margin, audit - audit.mean(-1, keepdim=True)))


@torch.no_grad()
def evaluate_batch(probe, rows, keys, marker, anchors, target, channels):
    rows, last, _, _ = append_control(rows, keys, marker)
    loc = torch.arange(len(keys)), last
    places = (rows["input_ids"][..., None] == keys[:, None, :]).any(-1)
    places &= torch.arange(places.shape[1]) < last[:, None]
    assert torch.all(places.sum(-1) == 3)
    positions = places.nonzero()[:, 1].reshape(len(keys), 3).T
    prefix, clean_score = capture_suffix(probe, rows, keys, target - 2)
    original, ports = source_state(prefix, loc, positions, STRENGTHS[0], channels)
    tape = replace(prefix, hidden=original, records=prefix.records[1:])
    assert torch.equal(tape.score(), clean_score)
    tape = replace(tape, final=last)
    block = tape.records[0][0]
    weights = prefix.records[0][0].mlp.c_proj.weight[channels].double()
    directions = [
        (ports[loc[0], pos][:, channels].double() @ weights) for pos in positions
    ]
    projected, outputs, probs = capture_attention(tape, original)
    relays, clean = compile_sources(
        original, projected, probs, outputs, block, positions, directions, loc
    )
    mixture = prepare_mixture(relays, clean)
    torch.testing.assert_close(
        compose(relays, STRENGTHS[0], mixture)[0], clean, rtol=0, atol=2e-12
    )
    results = []
    for strengths in STRENGTHS:
        states, _ = source_state(prefix, loc, positions, strengths, channels)
        _, measured, probabilities = capture_attention(tape, states)
        live_prob = torch.stack(
            [probabilities[loc[0], :, loc[1], pos] for pos in positions], dim=-1
        ).double()
        compact, prob = compose(relays, strengths, mixture)
        # Isolated curves include each edit's nonlinear response before adding them.
        sums = clean + sum(
            relay.predict(t * t)[0] - clean
            for relay, t in zip(relays, strengths, strict=True)
        )
        row = {
            "actual": measured[loc].reshape_as(clean).double(),
            "compact": compact,
            "additive": sums,
            "prob_error": (prob - live_prob).abs(),
        }
        if all(strengths):
            row["actual_score"] = score(tape, states, anchors, loc)
            for arm in ("compact", "additive"):
                row[arm + "_score"] = score(tape, states, anchors, loc, row[arm])
        results.append(row)
    return results


def evaluate():
    probe = Probe("gpt2")
    probe.model.requires_grad_(False)
    (marker,) = probe.tokenizer.encode(".", add_special_tokens=False)
    rows, keys = quartets("test", probe.tokenizer)
    anchors = probe.head[token_ids(probe, ANCHORS)].double()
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
                    anchors,
                    target,
                    channels,
                )
            )
        columns = [
            {key: torch.cat([batch[key] for batch in group]) for key in group[0]}
            for group in zip(*batches, strict=True)
        ]
        trials, interactions = summarize(columns)
        blocks[str(target)] = {
            "channels": channels.tolist(),
            "trials": trials,
            "head_interactions": interactions,
        }
        print(f"Completed GPT-2 block {target} on {len(keys)} prompts.", flush=True)
    return {
        "format": "visuaml-local-gpt2-attention-composition-v1",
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
        print("Reproduced GPT-2 attention composition at both depths.")
    for block, row in result["blocks"].items():
        print(block, row["head_interactions"], flush=True)


if __name__ == "__main__":
    main()
