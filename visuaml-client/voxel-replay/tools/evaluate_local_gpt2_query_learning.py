"""Learn shared query offsets in pretrained GPT-2 and test held-out transfer."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import rotate_half

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import LABEL, Probe, quartets
from evaluate_local_gpt2_attention_composition import capture_attention
from evaluate_local_qwen_head_relay import heads as qwen_heads
from evaluate_local_qwen_token_relays import RelayTape
from residual_suffix import capture_suffix

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-gpt2-query-learning.json"
)
RANK = 8
RADII = (2.0, 8.0, 24.0)
STEPS = 28


@dataclass
class Sample:
    residual: torch.Tensor
    probability: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    readout: torch.Tensor
    labels: torch.Tensor
    clean: torch.Tensor
    audit: torch.Tensor
    rows: dict
    final: torch.Tensor


def terminal(probe, sample, heads):
    block = probe.blocks[-1]
    if hasattr(block, "self_attn"):
        residual = sample.residual + block.self_attn.o_proj(heads.flatten(1).float())
        return probe.model.norm(
            residual + block.mlp(block.post_attention_layernorm(residual))
        ).double()
    residual = sample.residual + block.attn.c_proj(heads.flatten(1).float())
    return probe.model.ln_f(residual + block.mlp(block.ln_2(residual))).double()


def weighted_values(sample, shift):
    shifts = shift.expand(sample.keys.shape[0], -1, -1)
    changed = torch.einsum("bhd,bhsd->bhs", shifts, sample.keys)
    p = (sample.probability.log() + changed).softmax(-1)
    return torch.einsum("bhs,bhsv->bhv", p, sample.values)


def margins(probe, sample, shift):
    return (
        terminal(probe, sample, weighted_values(sample, shift)) * sample.readout
    ).sum(-1)


@torch.no_grad()
def prepare(probe, split, anchors):
    rows, tokens = quartets(split, probe.tokenizer)
    return prepare_rows(probe, rows, tokens, LABEL.repeat(len(tokens) // 4), anchors)


@torch.no_grad()
def query_tensors(tape, loc):
    block = tape.records[0][0]
    if hasattr(block, "self_attn"):
        attn = block.self_attn
        trace = qwen_heads(RelayTape(tape, loc), tape.hidden)
        key, value = (
            t.unflatten(-1, (-1, attn.head_dim)).transpose(1, 2).double()
            for t in (trace.keys, trace.values)
        )
        cos, sin = (
            t.expand(len(tape.hidden), -1, -1).double()
            for t in tape.records[0][2]["position_embeddings"]
        )
        rotated = key * cos[:, None] + rotate_half(key) * sin[:, None]
        # Pull the key into the coordinates of the raw query at the readout.
        key = (
            rotated * cos[loc][:, None, None]
            - rotate_half(rotated) * sin[loc][:, None, None]
        )
        return (
            key.repeat_interleave(attn.num_key_value_groups, dim=1) * attn.scaling,
            value.repeat_interleave(attn.num_key_value_groups, dim=1),
            trace.weights.double(),
        )

    projected, _, weights = capture_attention(tape, tape.hidden)
    width = tape.hidden.shape[-1]
    dim = block.attn.head_dim
    assert (
        block.attn.scale_attn_weights and not block.attn.scale_attn_by_inverse_layer_idx
    )
    _, key, value = projected.split(width, dim=-1)
    key, value = [
        t.unflatten(-1, (-1, dim)).transpose(1, 2).double() for t in (key, value)
    ]
    return key / dim**0.5, value, weights[loc[0], :, loc[1]].double()


@torch.no_grad()
def prepare_rows(probe, rows, tokens, labels, anchors):
    tape, clean = capture_suffix(probe, rows, tokens, len(probe.blocks) - 2)
    loc = torch.arange(len(tokens)), tape.final
    key, value, probability = query_tensors(tape, loc)
    probability /= probability.sum(-1, keepdim=True)
    audit = tape.final_activations().double() @ anchors.T
    sample = Sample(
        tape.hidden[loc],
        probability,
        key,
        value,
        tape.readout,
        labels,
        clean,
        audit,
        rows,
        tape.final,
    )
    torch.testing.assert_close(
        margins(probe, sample, torch.zeros_like(key[:, :, 0])), clean, rtol=0, atol=1e-5
    )
    return sample


def jacobian(probe, sample):
    zero = torch.zeros_like(sample.keys[:, :, 0]).requires_grad_()
    candidate = weighted_values(sample, zero)
    clean = terminal(probe, sample, candidate)
    response = (clean * sample.readout).sum(-1)
    measured = torch.autograd.grad(response.sum(), zero, retain_graph=True)[0]
    downstream = torch.autograd.grad(response.sum(), candidate)[0]
    key_center = sample.keys - torch.einsum(
        "bhs,bhsd->bhd", sample.probability, sample.keys
    ).unsqueeze(-2)
    audit = torch.einsum(
        "bhs,bhsd,bhsv,bhv->bhd",
        sample.probability,
        key_center,
        sample.values,
        downstream,
    )
    torch.testing.assert_close(measured, audit, rtol=0, atol=1e-12)
    return measured.flatten(1)


def loss(margin, labels):
    return F.softplus(-labels * margin).mean()


def fit(probe, sample, directions, radius, mode, jac):
    flat = jac.shape[1]
    shape = sample.keys.shape[1], sample.keys.shape[-1]
    coords = torch.zeros(
        flat if directions is None else directions.shape[1], dtype=torch.float64
    )
    clean = margins(probe, sample, coords.new_zeros(shape))
    history = []
    for _ in range(STEPS):
        coords.requires_grad_()
        vector = coords if directions is None else directions @ coords
        if mode == "tangent":
            pred = clean + jac @ vector
        else:
            pred = margins(probe, sample, vector.reshape(shape))
        target = loss(pred, sample.labels)
        gradient = torch.autograd.grad(target, coords)[0]
        with torch.no_grad():
            history.append(float(target))
            coords = coords - radius * 0.15 * gradient / gradient.norm().clamp_min(1e-8)
            coords *= radius / coords.norm().clamp_min(radius)
    return (coords if directions is None else directions @ coords).reshape(
        shape
    ), history


@torch.no_grad()
def live_hidden(probe, sample, shift):
    block = probe.blocks[-1]
    if hasattr(block, "self_attn"):
        port = block.self_attn.q_proj
        width = port.out_features
    else:
        port = block.attn.c_attn
        width = block.attn.split_size
    loc = torch.arange(len(sample.final)), sample.final

    def edit(_, _args, output):
        next_value = output.clone()
        next_value[loc[0], loc[1], :width] += shift.flatten(start_dim=-2).float()
        return next_value

    with ExitStack() as scope:
        hook = port.register_forward_hook(edit)
        scope.callback(hook.remove)
        states = probe.model(**sample.rows, use_cache=False).last_hidden_state
    return states[loc].double()


@torch.no_grad()
def measure(probe, sample, shift, anchors, tangent):
    hidden = terminal(probe, sample, weighted_values(sample, shift))
    estimate = (hidden * sample.readout).sum(-1)
    live = live_hidden(probe, sample, shift)
    observed = (live * sample.readout).sum(-1)
    torch.testing.assert_close(estimate, observed, rtol=0, atol=3e-5)
    audit_delta = live @ anchors.T - sample.audit
    score = observed * sample.labels
    return {
        "loss": float(loss(observed, sample.labels)),
        "correct": int((score > 0).sum()),
        "mean_signed_margin": float(score.mean()),
        "audit_logit_change_rms": float(audit_delta.square().mean().sqrt()),
        "forecast_margin_error_rms": float(
            (sample.clean + tangent @ shift.flatten() - observed).square().mean().sqrt()
        ),
        "cached_max_error": float((estimate - observed).abs().max()),
    }


def evaluate():
    probe = Probe("gpt2")
    probe.model.requires_grad_(False)
    anchors = probe.head[token_ids(probe, ANCHORS)].double()
    samples = {split: prepare(probe, split, anchors) for split in ("train", "test")}
    tangents = {name: jacobian(probe, sample) for name, sample in samples.items()}
    train = samples["train"]
    jac = tangents["train"]
    _, sigma, right = torch.linalg.svd(jac, full_matrices=False)
    fitted_basis = right[:RANK].T.contiguous()
    policies = {
        "margin": (fitted_basis, "live"),
        "tangent": (fitted_basis, "tangent"),
        "full": (None, "live"),
    }
    for seed in (42, 71, 99):
        random = torch.randn(
            jac.shape[1],
            RANK,
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.float64,
        )
        policies[f"random-{seed}"] = (torch.linalg.qr(random).Q, "live")
    shape = train.keys.shape[1], train.keys.shape[-1]
    baseline = {
        name: measure(
            probe,
            sample,
            torch.zeros(shape, dtype=torch.float64),
            anchors,
            tangents[name],
        )
        for name, sample in samples.items()
    }
    results = {}
    for radius in RADII:
        arms = {}
        for name, (basis, mode) in policies.items():
            update, trace = fit(probe, train, basis, radius, mode, jac)
            arms[name] = {
                "norm": float(update.norm()),
                "loss_trace": trace,
                **{
                    split: measure(probe, sample, update, anchors, tangents[split])
                    for split, sample in samples.items()
                },
            }
        results[str(radius)] = arms
        print(f"Completed query update norm budget {radius}.", flush=True)
    return {
        "format": "visuaml-local-gpt2-query-learning-v1",
        "revision": probe.revision,
        "rows": {name: len(sample.labels) for name, sample in samples.items()},
        "rank": RANK,
        "steps": STEPS,
        "baseline": baseline,
        "budgets": results,
        "train_jacobian_top_rank_energy": float(
            sigma[:RANK].square().sum() / sigma.square().sum()
        ),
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
        print("Reproduced the query learning experiment.")
    for radius, row in result["budgets"].items():
        print(
            radius, {name: arm["test"]["loss"] for name, arm in row.items()}, flush=True
        )


if __name__ == "__main__":
    main()
