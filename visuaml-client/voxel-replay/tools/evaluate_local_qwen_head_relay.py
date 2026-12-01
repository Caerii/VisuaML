"""Resolve the earlier-token Qwen relay into attention weights, values, and heads."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gated_model_transfer import memo, source
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_three_gate import A, OUT as THREE
from evaluate_local_qwen_token_relays import (
    OUT as RELAYS,
    SCALE,
    RelayTape,
    advance,
    append_control,
    response,
    source_edit,
    trajectory,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-head-relay.json"
WIDTH = 3
METHODS = (
    "residual_selected",
    "joint_residual",
    "joint_score",
    "magnitude",
    "random",
    "key_only",
    "value_only",
    "all",
)


@dataclass(frozen=True)
class HeadTrace:
    keys: torch.Tensor
    values: torch.Tensor
    weights: torch.Tensor
    joined: torch.Tensor
    actual: torch.Tensor


@torch.no_grad()
def heads(tape, states, restore=None):
    block = tape.suffix.records[0][0]
    maps = block.self_attn
    index = tape.final_rows
    saved = {}

    def save(_, _args, out):
        saved["actual"], saved["weights"] = (
            out[0][index],
            out[1][index[0], :, index[1], :],
        )

    def restore_token(indices, prior):
        def update(_, _args, out):
            p = out.clone()
            p[indices] = prior[indices]
            return p

        return update

    with ExitStack() as context:
        if restore is not None:
            port, indices, prior = restore
            handle = port.register_forward_hook(restore_token(indices, prior))
            context.callback(handle.remove)
        hooks = (
            maps.k_proj.register_forward_hook(memo(saved, "keys")),
            maps.v_proj.register_forward_hook(memo(saved, "values")),
            maps.o_proj.register_forward_pre_hook(memo(saved, "joined", True)),
            maps.register_forward_hook(save),
        )
        for handle in hooks:
            context.callback(handle.remove)
        advance(tape, 0, states)
    return HeadTrace(**saved)


def attention_parts(tape, old, new, earlier):
    block = tape.suffix.records[0][0]
    attn = block.self_attn
    head_count = old.weights.shape[1]
    d = attn.head_dim
    pairs = (old.values, new.values)
    values = [
        v.reshape(v.size(0), v.size(1), -1, d)
        .repeat_interleave(attn.num_key_value_groups, dim=2)
        .to(torch.float64)
        for v in pairs
    ]
    x, y = [r.weights.to(torch.float64) for r in (old, new)]
    a, b = values
    batch = torch.arange(len(earlier))
    loc = tape.final_rows

    def contract(weights, values):
        return torch.einsum("bhs,bshd->bhd", weights, values)

    q = contract(y - x, a)
    v = contract(x, b - a)
    mixed = contract(y - x, b - a)
    head_delta = (
        (new.joined[loc] - old.joined[loc]).reshape(-1, head_count, d).to(torch.float64)
    )
    local_error = float((head_delta - q - v - mixed).norm() / head_delta.norm())
    assert local_error < 3e-4
    # A affects just one token's input to this block.
    rest = torch.arange(a.shape[1])[None, :] != earlier[:, None]
    assert torch.equal(a[rest], b[rest])
    source_p = x[batch, :, earlier]
    source_q = y[batch, :, earlier]
    scale = (1 - source_q) / (1 - source_p).clamp_min(1e-12)
    expected = y - x * scale[:, :, None]
    expected = expected.masked_fill(~rest[:, None, :], 0)
    odds_error = float(expected.abs().max())
    assert odds_error < 2e-6
    return (
        (q, v, mixed),
        head_delta,
        float(q.norm()),
        float(v.norm()),
        float(mixed.norm()),
        local_error,
        odds_error,
    )


def projected_heads(attn, head_delta):
    weight = attn.o_proj.weight.detach().to(torch.float64)
    count, d = head_delta.shape[1:]
    return torch.einsum("bhd,ohd->bho", head_delta, weight.reshape(-1, count, d))


def greedy_head_set(terms):
    remainder = terms.sum(dim=1)
    selected = []
    for _ in range(WIDTH):
        error = (remainder[:, None] - terms).square().sum(dim=(0, 2))
        error[selected] = torch.inf
        head = int(error.argmin())
        selected.append(head)
        remainder = remainder - terms[:, head]
    return selected


def capture_pair(probe, encoding, keys, marker, channels):
    rows, last, earlier, _ = append_control(encoding, keys, marker)
    data = source(probe, rows, keys, A)
    tape = RelayTape(replace(data[1], final=last), (torch.arange(len(keys)), last))
    original = tape.suffix.hidden
    moved = source_edit(data, earlier, channels[0])
    cold, edited = heads(tape, original), heads(tape, moved)
    return tape, original, moved, earlier, cold, edited


def exact_head_set(terms):
    """Choose the size-three set with the smallest signed reconstruction error."""
    vectors = terms.swapaxes(0, 1).reshape(terms.shape[1], -1)
    gram = vectors @ vectors.T
    subsets = torch.combinations(torch.arange(len(vectors)), r=WIDTH)
    error = gram[subsets[:, :, None], subsets[:, None, :]].sum(dim=(1, 2))
    error -= 2 * gram.sum(dim=1)[subsets].sum(dim=1)
    return subsets[int(error.argmin())].tolist()


def local_score_gradient(tape, clean_input, effect, c_attention, channels):
    # Only token-local MLPs act after the readout attention is clamped.
    blocks = [record[0] for record in tape.suffix.records]
    starts = (clean_input + 0.5 * effect).detach().requires_grad_(True)

    def update(block, x, chosen, active):
        m = block.mlp
        z = block.post_attention_layernorm(x)
        product = m.act_fn(m.gate_proj(z)) * m.up_proj(z)
        if active:
            scale = torch.ones(product.shape[-1], dtype=product.dtype)
            scale[chosen] = 1 - SCALE**2
            product = product * scale
        return x + m.down_proj(product)

    def score(x):
        return (tape.suffix.norm(x).to(torch.float64) * tape.suffix.readout).sum()

    contrasts = []
    for on_b in (False, True):
        before_c = update(blocks[0], starts, channels[1], on_b) + c_attention[int(on_b)]
        after_c = [
            score(update(blocks[1], before_c, channels[2], c)) for c in (False, True)
        ]
        contrasts.append(after_c[1] - after_c[0])
    return torch.autograd.grad(contrasts[1] - contrasts[0], starts)[0].to(torch.float64)


def training(probe, marker, channels):
    rows, keys = quartets("train", probe.tokenizer)
    projections, task_scores = [], []
    for i in (0, 8):
        group = slice(i, i + 8)
        tape, original, _, earlier, old, new = capture_pair(
            probe, slice_encoding(rows, group), keys[group], marker, channels
        )
        _, delta, *_ = attention_parts(tape, old, new, earlier)
        _, reference_attention = trajectory(
            tape, original, channels, (None, None, None)
        )
        terms = projected_heads(tape.suffix.records[0][0].self_attn, delta)
        gradient = local_score_gradient(
            tape,
            original[tape.final_rows] + old.actual,
            new.actual - old.actual,
            reference_attention[1:],
            channels,
        )
        projections.append(terms)
        task_scores.append((terms * gradient[:, None, :]).sum(dim=2, keepdim=True))
    train = torch.cat(projections)
    norms = train.square().mean(dim=(0, 2))
    rng = torch.Generator().manual_seed(79722)
    return {
        "residual_selected": greedy_head_set(train),
        "joint_residual": exact_head_set(train),
        "joint_score": exact_head_set(torch.cat(task_scores)),
        "magnitude": torch.argsort(norms, descending=True, stable=True)[
            :WIDTH
        ].tolist(),
        "random": torch.randperm(train.shape[1], generator=rng)[:WIDTH].tolist(),
    }


@torch.no_grad()
def evaluate_batch(
    probe, rows, keys, marker, channels, chosen, anchor_head, check_ports
):
    tape, original, moved, earlier, old, new = capture_pair(
        probe, rows, keys, marker, channels
    )
    loc = tape.final_rows
    block = tape.suffix.records[0][0]
    attn = block.self_attn
    (q, v, mixed), delta, q_norm, v_norm, m_norm, error, odds_error = attention_parts(
        tape, old, new, earlier
    )
    if check_ports:
        restore_at = (loc[0], earlier)
        keep_values = heads(tape, moved, (attn.v_proj, restore_at, old.values))
        keep_keys = heads(tape, moved, (attn.k_proj, restore_at, old.keys))
        for captured, effect in ((keep_values, q), (keep_keys, v)):
            predicted = old.joined[loc].to(torch.float64) + effect.flatten(1)
            torch.testing.assert_close(
                captured.joined[loc].to(torch.float64), predicted, atol=3e-6, rtol=3e-6
            )
    baseline, reference_attention = trajectory(
        tape, original, channels, (None, None, None)
    )
    base = torch.stack(
        [response(tape, row, channels[2], anchor_head) for row in baseline]
    )
    assert torch.equal(attn.o_proj(new.joined)[loc], new.actual)

    def with_heads(value):
        joined = new.joined.clone()
        joined[loc] = value.flatten(1).to(joined.dtype)
        attention = attn.o_proj(joined)[loc]
        end, _ = trajectory(
            tape, moved, channels, (attention, *reference_attention[1:])
        )
        return torch.stack(
            [response(tape, gate, channels[2], anchor_head) for gate in end]
        )

    cold = old.joined[loc].reshape_as(delta).to(torch.float64)
    actual = new.joined[loc].reshape_as(delta).to(torch.float64)
    conditions = {"all": actual, "key_only": cold + q, "value_only": cold + v}
    for name, selected in chosen.items():
        kept = cold.clone()
        kept[:, selected] = actual[:, selected]
        conditions[name] = kept
    assert torch.equal(with_heads(cold), base)
    output = {}
    for name, value in conditions.items():
        reached = with_heads(value)
        shift = reached - base
        triple = shift[1, 1] - shift[1, 0] - shift[0, 1] + shift[0, 0]
        output[name] = {
            "joint": reached[1, 1, :, 0],
            "single": shift[0, 0, :, 0],
            "triple": triple[:, 0],
            "audit": triple[:, 1:],
        }
    return output, (q_norm, v_norm, m_norm, error, odds_error)


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    frozen = json.loads(THREE.read_bytes())
    prior = json.loads(RELAYS.read_bytes())
    assert probe.revision == frozen["revision"] == prior["revision"]
    channels = [torch.tensor(c) for c in frozen["channels"]]
    marker = probe.tokenizer.encode(".", add_special_tokens=False)
    assert len(marker) == 1
    marker = marker[0]
    selected = training(probe, marker, channels)
    encoding, keys = quartets("test", probe.tokenizer)
    anchor_head = probe.head[token_ids(probe, ANCHORS)].to(torch.float64)
    groups = {name: [] for name in METHODS}
    diagnostics = []
    for start in range(0, len(keys), BATCH):
        interval = slice(start, start + BATCH)
        data, errors = evaluate_batch(
            probe,
            slice_encoding(encoding, interval),
            keys[interval],
            marker,
            channels,
            selected,
            anchor_head,
            start == 0,
        )
        for name, row in data.items():
            groups[name].append(row)
        diagnostics.append(errors)
    actual = {
        name: {key: torch.cat([row[key] for row in batch]) for key in batch[0]}
        for name, batch in groups.items()
    }
    reference = actual["all"]
    assert reference["joint"].tolist() == prior["arms"]["clamp_23"]["joint_score"]
    stats = {}
    for name, values in actual.items():
        stats[name] = {
            "single_rms": float(rms(values["single"])),
            "triple_rms": float(rms(values["triple"])),
            "triple_relative_error": float(
                rms(values["triple"] - reference["triple"]) / rms(reference["triple"])
            ),
            "audit_relative_error": float(
                (values["audit"] - reference["audit"]).norm()
                / reference["audit"].norm()
            ),
            "single_scores": values["single"].tolist(),
            "triple_scores": values["triple"].tolist(),
        }
    q, v, m, err, odds = torch.tensor(diagnostics, dtype=torch.float64).T
    return {
        "format": "visuaml-local-qwen-head-relay-v1",
        "revision": probe.revision,
        "target_block": 22,
        "test_rows": len(reference["joint"]),
        "selected": selected,
        "all_heads_match_prior": True,
        "independent_key_value_hooks": True,
        "preprojection_component_norms": {
            "routing": float(q.norm()),
            "values": float(v.norm()),
            "mixed": float(m.norm()),
        },
        "max_reconstruction_error": float(err.max()),
        "max_other_key_probability_error": float(odds.max()),
        "methods": stats,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    r = evaluate()
    s = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(s, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(s) == json.loads(OUT.read_bytes())
        print(
            "Reproduced the pretrained attention head relay and independent key/value controls."
        )
    print(r["preprojection_component_norms"], r["selected"])
    for name, row in r["methods"].items():
        print(
            name,
            {key: value for key, value in row.items() if not isinstance(value, list)},
        )


if __name__ == "__main__":
    main()
