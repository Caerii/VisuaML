"""Replay a single-source attention relay from cached one-token statistics."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import rotate_half

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gated_model_transfer import injected, source
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_head_relay import heads
from evaluate_local_qwen_three_gate import A, OUT as THREE
from evaluate_local_qwen_token_relays import (
    RelayTape,
    append_control,
    response,
    trajectory,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-qwen-one-token-attention.json"
)
SCALES = (0.25, 0.5, 0.75, 0.9)


@dataclass(frozen=True)
class Relay:
    rms_terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    logit_numerator: torch.Tensor
    logit_direction: torch.Tensor
    value_bias: torch.Tensor
    value_numerator: torch.Tensor
    value_direction: torch.Tensor
    source_probability: torch.Tensor
    other_value: torch.Tensor

    def source_terms(self, strength):
        constant, linear, quadratic = self.rms_terms
        sigma = (constant + strength * (linear + strength * quadratic)).sqrt()
        values = (
            self.value_bias
            + (self.value_numerator - strength * self.value_direction)
            / sigma[..., None]
        )
        score_change = (
            self.logit_numerator - strength * self.logit_direction
        ) / sigma - self.logit_numerator / constant.sqrt()
        return values, score_change

    def predict(self, strength):
        values, score_change = self.source_terms(strength)
        chance = torch.sigmoid(torch.logit(self.source_probability) + score_change)
        update = self.other_value + chance[:, :, None] * (values - self.other_value)
        return update, chance


def prepare(tape, capture, earlier, upstream, cold):
    _, suffix, _, _, saved = capture
    block = tape.suffix.records[0][0]
    attn = block.self_attn
    loc = tape.final_rows
    src = loc[0], earlier
    x = suffix.hidden[src].to(torch.float64)
    product = (saved["a"][src] * saved["b"][src])[:, upstream].to(torch.float64)
    d = product @ capture[0].mlp.down_proj.weight[:, upstream].to(torch.float64).T
    norm = block.input_layernorm
    key = cold.keys[src].to(torch.float64)
    value = cold.values[src].to(torch.float64)
    bias = torch.cat((attn.k_proj.bias, attn.v_proj.bias)).to(torch.float64)
    weights = torch.cat((attn.k_proj.weight, attn.v_proj.weight)).to(torch.float64)
    epsilon = norm.variance_epsilon
    sigma = (x.square().mean(dim=-1, keepdim=True) + epsilon).sqrt()
    numerator = (torch.cat((key, value), dim=-1) - bias) * sigma
    direction = F.linear(d * norm.weight.to(torch.float64), weights)
    cos, sin = tape.suffix.records[0][2]["position_embeddings"]

    def rotary_at(positions):
        return tuple(
            component.expand(len(x), -1, -1)[loc[0], positions, None].to(torch.float64)
            for component in (cos, sin)
        )

    qc, qs = rotary_at(loc[1])
    query = (
        attn.q_proj(norm(suffix.hidden[loc]))
        .reshape(len(x), -1, attn.head_dim)
        .to(torch.float64)
    )
    query = query * qc + rotate_half(query) * qs
    kc, ks = rotary_at(earlier)
    chance = cold.weights[loc[0], :, earlier].to(torch.float64)
    assert torch.all((chance > 0) & (chance < 0.999))
    source_value = value.reshape(len(x), -1, attn.head_dim).repeat_interleave(
        attn.num_key_value_groups, dim=1
    )
    clean = cold.joined[loc].reshape_as(query).to(torch.float64)
    other = (clean - chance[:, :, None] * source_value) / (1 - chance[:, :, None])

    def shared(v):
        return v.reshape(len(x), -1, attn.head_dim).repeat_interleave(
            attn.num_key_value_groups, dim=1
        )

    key_numerator, value_numerator = numerator.chunk(2, dim=-1)
    key_direction, value_direction = direction.chunk(2, dim=-1)

    def key_score(v):
        key_heads = v.reshape(len(x), -1, attn.head_dim)
        rotated = key_heads * kc + rotate_half(key_heads) * ks
        repeated = rotated.repeat_interleave(attn.num_key_value_groups, dim=1)
        return (query * repeated).sum(dim=-1) * attn.scaling

    result = Relay(
        (
            sigma.square(),
            -2 * (x * d).mean(dim=-1, keepdim=True),
            d.square().mean(dim=-1, keepdim=True),
        ),
        key_score(key_numerator),
        key_score(key_direction),
        bias.chunk(2)[1]
        .reshape(1, -1, attn.head_dim)
        .repeat_interleave(attn.num_key_value_groups, dim=1),
        shared(value_numerator),
        shared(value_direction),
        chance,
        other,
    )
    rebuilt, p = result.predict(0.0)
    torch.testing.assert_close(rebuilt, clean, atol=2e-12, rtol=0)
    torch.testing.assert_close(p, chance, atol=2e-12, rtol=0)
    return result


def end_scores(tape, states, channels, anchors, reference, replacement=None):
    end, _ = trajectory(tape, states, channels, (replacement, *reference[1:]))
    two = torch.stack([response(tape, q, channels[2], anchors) for q in end])
    triple = two[1, 1] - two[1, 0] - two[0, 1] + two[0, 0]
    return two[1, 1], triple


@torch.no_grad()
def evaluate_batch(probe, rows, keys, marker, channels, anchor_head):
    rows, last, earlier, _ = append_control(rows, keys, marker)
    data = source(probe, rows, keys, A)
    original = data[1].hidden
    tape = RelayTape(replace(data[1], final=last), (torch.arange(len(keys)), last))
    old = heads(tape, original)
    model = prepare(tape, data, earlier, channels[0], old)
    _, refs = trajectory(tape, original, channels, (None, None, None))
    attn = tape.suffix.records[0][0].self_attn
    loc = tape.final_rows
    base_raw = old.joined[loc].reshape_as(model.other_value).to(torch.float64)
    _, tangent = torch.func.jvp(
        lambda s: model.predict(s)[0],
        (torch.tensor(0.0, dtype=torch.float64),),
        (torch.tensor(1.0, dtype=torch.float64),),
    )
    output = {}
    for t in SCALES:
        edit = injected(
            (*data[:3], (loc[0], earlier), data[-1]), channels[0], 1 + t, 1 - t
        )
        measured = heads(tape, edit)
        true_prob = measured.weights[loc[0], :, earlier].to(torch.float64)
        real_heads = measured.joined[loc].reshape_as(base_raw).to(torch.float64)
        true_joint, true_triple = end_scores(tape, edit, channels, anchor_head, refs)
        analytic, probability = model.predict(t * t)
        linear = base_raw + t * t * tangent
        changes = {}
        for method, heads_at_target in (("analytic", analytic), ("linear", linear)):
            act = old.joined.clone()
            act[loc] = heads_at_target.flatten(1).to(act.dtype)
            revised = attn.o_proj(act)[loc]
            joint, triple = end_scores(tape, edit, channels, anchor_head, refs, revised)
            changes[method] = {
                "head_error": (heads_at_target - real_heads).flatten(1).norm(dim=1),
                "score_error": joint - true_joint,
                "conditional_error": triple - true_triple,
                "joint_scores": joint[:, 0],
            }
        output[t] = {
            "head_change": (real_heads - base_raw).flatten(1).norm(dim=1),
            "probability_error": (true_prob - probability).abs().amax(dim=1),
            "actual_joint": true_joint[:, 0],
            "actual_conditional_triple": true_triple[:, 0],
            "methods": changes,
        }
    return output


def summarize(t, rows):
    baseline = rms(torch.cat([row["head_change"] for row in rows]))
    output = {
        "scale": t,
        "head_change_rms": float(baseline),
        "actual_joint": torch.cat([row["actual_joint"] for row in rows]).tolist(),
        "actual_conditional_triple": torch.cat(
            [row["actual_conditional_triple"] for row in rows]
        ).tolist(),
        "max_probability_error": float(
            torch.cat([row["probability_error"] for row in rows]).max()
        ),
        "methods": {},
    }
    for name in rows[0]["methods"]:
        m = [row["methods"][name] for row in rows]
        joint = torch.cat([a["score_error"] for a in m])
        triple = torch.cat([a["conditional_error"] for a in m])
        output["methods"][name] = {
            "relative_head_error": float(
                rms(torch.cat([a["head_error"] for a in m])) / baseline
            ),
            "joint_name_error_rms": float(rms(joint[:, 0])),
            "joint_audit_error_rms": float(joint[:, 1:].square().mean().sqrt()),
            "triple_name_error_rms": float(rms(triple[:, 0])),
            "joint_scores": torch.cat([a["joint_scores"] for a in m]).tolist(),
        }
    return output


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    prior = json.loads(THREE.read_bytes())
    assert probe.revision == prior["revision"]
    channels = [torch.tensor(i) for i in prior["channels"]]
    marker = probe.tokenizer.encode(".", add_special_tokens=False)
    assert len(marker) == 1
    marker = marker[0]
    encoding, keys = quartets("test", probe.tokenizer)
    anchors = probe.head[token_ids(probe, ANCHORS)].to(torch.float64)
    grouped = {t: [] for t in SCALES}
    for start in range(0, len(keys), BATCH):
        group = slice(start, start + BATCH)
        batch = evaluate_batch(
            probe,
            slice_encoding(encoding, group),
            keys[group],
            marker,
            channels,
            anchors,
        )
        for t, row in batch.items():
            grouped[t].append(row)
    results = [summarize(t, rows) for t, rows in grouped.items()]
    return {
        "format": "visuaml-local-qwen-one-token-attention-v1",
        "revision": probe.revision,
        "rows": len(keys),
        "trials": results,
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
        print("Reproduced the analytic relay and recorded model scores.")
    for row in r["trials"]:
        print(
            row["scale"],
            row["max_probability_error"],
            {
                name: {k: v for k, v in method.items() if k != "joint_scores"}
                for name, method in row["methods"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
