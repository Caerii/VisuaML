"""Compare gated midpoint mechanisms in local Gemma 2 and Qwen 2.5 snapshots."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass, replace
from itertools import permutations
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_local_binding_interactions import Probe, quartets, slice_encoding
from evaluate_local_qwen_mlp_midpoint import paths, split_product
from residual_suffix import capture_suffix

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-gated-model-transfer.json"
)
GEMMA_REV = "c5ebcd40d208330abc697524c919956e692655cf"
FAMILIES = ("qwen", "gemma")
PARTS = ("pre_rmsnorm", "gate_activation", "path_covariance", "post_rmsnorm")
WIDTH = 64
T = 0.5
PERMUTATIONS = tuple(permutations(range(3)))


def load(model):
    if model == "qwen":
        probe = Probe(model)
    else:
        root = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--google--gemma-2-2b"
            / "snapshots"
            / GEMMA_REV
        )
        lm = AutoModelForCausalLM.from_pretrained(
            root,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        probe = ModelView(
            lm.base_model,
            lm.get_output_embeddings().weight.detach(),
            tokenizer,
            GEMMA_REV,
        )
    probe.model.requires_grad_(False)
    return probe


@dataclass(frozen=True)
class ModelView:
    model: torch.nn.Module
    head: torch.Tensor
    tokenizer: object
    revision: str

    @property
    def blocks(self):
        return self.model.layers


def pre_norm(block):
    return (
        block.pre_feedforward_layernorm
        if hasattr(block, "pre_feedforward_layernorm")
        else block.post_attention_layernorm
    )


def post_norm(block, values):
    return (
        block.post_feedforward_layernorm(values)
        if hasattr(block, "post_feedforward_layernorm")
        else values
    )


def prompts(model, probe, split, groups):
    tokens, keys = quartets(split, probe.tokenizer)
    for group in groups:
        selected = slice(group * 4, group * 4 + 4)
        rows = slice_encoding(tokens, selected)
        if model == "gemma":
            prefix = torch.full((len(keys[selected]), 1), probe.tokenizer.bos_token_id)
            rows["input_ids"] = torch.cat((prefix, rows["input_ids"]), dim=1)
            rows["attention_mask"] = torch.cat(
                (torch.ones_like(prefix), rows["attention_mask"]), dim=1
            )
        yield rows, keys[selected]


def memo(collection, name, input_hook=False):
    if input_hook:

        def capture(_, args):
            collection[name] = args[0]
    else:

        def capture(_, _args, result):
            collection[name] = result

    return capture


@torch.no_grad()
def source(probe, rows, keys, origin):
    block = probe.blocks[origin]
    saved = {}
    with ExitStack() as stack:
        hooks = (
            pre_norm(block).register_forward_pre_hook(memo(saved, "residual", True)),
            block.mlp.act_fn.register_forward_hook(memo(saved, "a")),
            block.mlp.up_proj.register_forward_hook(memo(saved, "b")),
        )
        for handle in hooks:
            stack.callback(handle.remove)
        suffix, clean = capture_suffix(probe, rows, keys, origin)
    assert torch.equal(suffix.score(), clean)
    loc = torch.arange(len(keys)), suffix.final
    return block, suffix, clean, loc, saved


def positions(data):
    block, _, _, loc, tensors = data
    activity = (tensors["a"][loc] * tensors["b"][loc]).to(torch.float64)
    gain = block.mlp.down_proj.weight.detach().to(torch.float64).norm(dim=0)
    return torch.argsort(
        (activity.abs() * gain).mean(dim=0), descending=True, stable=True
    )[:WIDTH]


def change(tensor, loc, channels, multiplier):
    staged = tensor.clone()
    staged[loc[0][:, None], loc[1][:, None], channels] *= multiplier
    return staged


@torch.no_grad()
def injected(data, channels, left, right):
    block, tape, _, loc, tensors = data
    a = change(tensors["a"], loc, channels, left)
    b = change(tensors["b"], loc, channels, right)
    regenerated = tensors["residual"] + post_norm(block, block.mlp.down_proj(a * b))
    output = tape.hidden.clone()
    output[loc] = regenerated[loc]
    return output


@torch.no_grad()
def section(tape, start):
    dst, args, kwargs = tape.records[0]
    saved = {}
    hook = pre_norm(dst).register_forward_pre_hook(memo(saved, "mid", True))
    try:
        values = dst(start, *args, **kwargs)
    finally:
        hook.remove()
    return saved["mid"], values[0] if isinstance(values, tuple) else values


def head_score(tape, hidden, loc):
    for block, args, kwargs in tape.records[1:]:
        result = block(hidden, *args, **kwargs)
        hidden = result[0] if isinstance(result, tuple) else result
    return (tape.norm(hidden)[loc].to(torch.float64) * tape.readout).sum(dim=-1)


def allocate_output_norm(dst, anchor, changes):
    """Symmetrically allocate the finite output-normalization transport."""
    values = []
    for mask in range(8):
        endpoints = anchor + sum(changes[:, i] for i in range(3) if mask & (1 << i))
        values.append(post_norm(dst, endpoints.to(torch.float32)).to(torch.float64))
    allocation = torch.zeros_like(changes)
    for sequence in PERMUTATIONS:
        used = 0
        for i in sequence:
            extended = used | (1 << i)
            allocation[:, i] += values[extended] - values[used]
            used = extended
    return allocation / len(PERMUTATIONS)


@torch.no_grad()
def resolve(data, channels):
    _, tape, clean, loc, _ = data
    dst = tape.records[0][0]
    plus, minus = (
        section(tape, injected(data, channels, *scales))
        for scales in ((1 + T, 1.0), (1.0, 1 - T))
    )
    input_mean = ((plus[0].to(torch.float64) + minus[0].to(torch.float64)) / 2).to(
        torch.float32
    )
    output_mean = (plus[1].to(torch.float64) + minus[1].to(torch.float64)) / 2
    zp, zm = (pre_norm(dst)(item[0]) for item in (plus, minus))
    za = ((zp.to(torch.float64) + zm.to(torch.float64)) / 2).to(torch.float32)
    zr = pre_norm(dst)(input_mean)
    ap, bp = paths(dst.mlp, zp)
    am, bm = paths(dst.mlp, zm)
    ac, bc = paths(dst.mlp, za)
    ar, br = paths(dst.mlp, zr)
    parts, remainder = split_product(
        *(value[loc] for value in (ap, am, bp, bm, ac, bc, ar, br))
    )
    weight = dst.mlp.down_proj.weight.detach().to(torch.float64)
    vp, vm, vr = (dst.mlp.down_proj(a * b) for a, b in ((ap, bp), (am, bm), (ar, br)))
    vbar = (vp[loc].to(torch.float64) + vm[loc].to(torch.float64)) / 2
    raw = parts @ weight.T
    raw_error = torch.linalg.vector_norm(
        vbar - vr[loc].to(torch.float64) - raw.sum(1) - remainder @ weight.T
    )
    raw_scale = torch.linalg.vector_norm(vbar - vr[loc].to(torch.float64))
    output_defect = (
        post_norm(dst, vp)[loc].to(torch.float64)
        + post_norm(dst, vm)[loc].to(torch.float64)
    ) / 2 - post_norm(dst, vbar.to(torch.float32)).to(torch.float64)
    upstream = allocate_output_norm(dst, vr[loc].to(torch.float64), raw)
    effects = torch.cat((upstream, output_defect[:, None]), dim=1)
    reference = input_mean + post_norm(dst, vr)
    target = output_mean[loc] - reference[loc].to(torch.float64)
    score_base = head_score(tape, output_mean.to(torch.float32), loc)
    score_reference = head_score(tape, reference, loc)
    assert float(raw_error / raw_scale) < 0.002
    assert (
        float(
            torch.linalg.vector_norm(target - effects.sum(1))
            / torch.linalg.vector_norm(target)
        )
        < 0.003
    )
    scores = []
    for cut in range(len(PARTS)):
        staged = output_mean.to(torch.float32).clone()
        staged[loc] = (output_mean[loc] - effects[:, cut]).to(torch.float32)
        scores.append(score_base - head_score(tape, staged, loc))
    paired, reverse, reciprocal = (
        tape_score(data, start)
        for start in (
            injected(data, channels, 1 + T, 1 - T),
            injected(data, channels, 1 - T, 1 + T),
            injected(data, channels, 1 + T, 1 / (1 + T)),
        )
    )
    return {
        "finite_parts": torch.stack(scores, dim=1).tolist(),
        "stage_change": (score_base - score_reference).tolist(),
        "path_margin": (paired - clean).tolist(),
        "reciprocal_max_gap": float((reciprocal - clean).abs().max()),
        "swap_max_gap": float((reverse - paired).abs().max()),
        "raw_reconstruction_relative_error": float(raw_error / raw_scale),
        "wrapped_reconstruction_relative_error": float(
            torch.linalg.vector_norm(target - effects.sum(1))
            / torch.linalg.vector_norm(target)
        ),
        "after_norm_present": hasattr(dst, "post_feedforward_layernorm"),
        "paired": paired,
    }


def tape_score(data, start):
    return replace(data[1], hidden=start).score()


@torch.no_grad()
def live(probe, rows, keys, channels, origin):
    block = probe.blocks[origin]
    loc = torch.arange(len(keys)), rows["attention_mask"].sum(dim=1) - 1

    def rescale(multiplier):
        def hook(_, _args, out):
            return change(out, loc, channels, multiplier)

        return hook

    with ExitStack() as scope:
        hooks = (
            block.mlp.act_fn.register_forward_hook(rescale(1 + T)),
            block.mlp.up_proj.register_forward_hook(rescale(1 - T)),
        )
        for h in hooks:
            scope.callback(h.remove)
        out = probe.model(**rows, use_cache=False).last_hidden_state
    direction = probe.head[keys[:, 0]] - probe.head[keys[:, 1]]
    return (out[loc].to(torch.float64) * direction).sum(-1)


def evaluate(family):
    probe = load(family)
    origin = len(probe.blocks) - 3
    rows, keys = next(prompts(family, probe, "train", (0,)))
    channels = positions(source(probe, rows, keys, origin))
    batches = []
    for i, (rows, keys) in enumerate(prompts(family, probe, "test", (0, 9))):
        data = source(probe, rows, keys, origin)
        result = resolve(data, channels)
        expected = result.pop("paired")
        if i == 0:
            actual = live(probe, rows, keys, channels, origin)
            assert torch.equal(expected, actual)
        batches.append(result)
    finite = torch.tensor(
        [row for b in batches for row in b["finite_parts"]], dtype=torch.float64
    )
    total = torch.tensor(
        [row for b in batches for row in b["stage_change"]], dtype=torch.float64
    )
    return {
        "model": family,
        "revision": probe.revision,
        "activation": type(probe.blocks[origin].mlp.act_fn).__name__,
        "origin": origin,
        "destination": origin + 1,
        "selected_channels": channels.tolist(),
        "rms_finite_parts": finite.square().mean(0).sqrt().tolist(),
        "rms_stage_change": float(total.square().mean().sqrt()),
        "closure_relative_error": float(
            (total - finite.sum(dim=1)).norm() / total.norm()
        ),
        "live_first_batch_match": True,
        "batches": batches,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    parser.add_argument("--model", choices=FAMILIES)
    args = parser.parse_args()
    if args.write and args.model:
        parser.error("--write requires both models")
    torch.set_num_threads(8)
    models = []
    for family in (args.model,) if args.model else FAMILIES:
        row = evaluate(family)
        models.append(row)
        print(
            family,
            row["activation"],
            row["rms_finite_parts"],
            row["rms_stage_change"],
            row["closure_relative_error"],
            flush=True,
        )
    receipt = {
        "format": "visuaml-local-gated-model-transfer-v1",
        "parts": PARTS,
        "models": models,
    }
    encoded = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_bytes())
        saved["models"] = [
            m for m in saved["models"] if args.model is None or m["model"] == args.model
        ]
        assert json.loads(encoded) == saved
        print("Reproduced pretrained gate transfer.")


if __name__ == "__main__":
    main()
