"""Compare compact shared normalization with additive replay for three source edits."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe, quartets, slice_encoding
from evaluate_local_gated_model_transfer import change, post_norm, source
from evaluate_local_qwen_curvature_transport import rms
from evaluate_local_qwen_head_relay import heads
from evaluate_local_qwen_one_token_attention import end_scores, prepare
from evaluate_local_qwen_three_gate import A, OUT as THREE
from evaluate_local_qwen_token_relays import RelayTape, append_control, trajectory

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-qwen-attention-composition.json"
)
STRENGTHS = tuple(product((0.0, 0.9), repeat=3)) + ((0.3, 0.6, 0.9), (0.9, 0.6, 0.3))


def prepare_mixture(relays, clean):
    source_masses = torch.stack([relay.source_probability for relay in relays], dim=-1)
    rest_mass = 1 - source_masses.sum(dim=-1, keepdim=True)
    assert torch.all(rest_mass > 0)
    originals = torch.stack([relay.source_terms(0.0)[0] for relay in relays], dim=-2)
    rest_sum = clean - (source_masses[..., None] * originals).sum(dim=-2)
    return source_masses.log(), rest_mass.log(), rest_sum / rest_mass


def compose(relays, strengths, mixture):
    source_log_mass, rest_log_mass, rest_value = mixture
    revised = [
        relay.source_terms(t * t) for relay, t in zip(relays, strengths, strict=True)
    ]
    values = torch.stack([value for value, _ in revised], dim=-2)
    changes = torch.stack([delta for _, delta in revised], dim=-1)
    # Normalize the edited tokens and the unchanged bucket together.
    probability = torch.cat((source_log_mass + changes, rest_log_mass), dim=-1).softmax(
        -1
    )
    output = (probability[..., :-1, None] * values).sum(dim=-2)
    return output + probability[..., -1:] * rest_value, probability[..., :-1]


def edit_sources(data, positions, channels, strengths):
    block, suffix, _, loc, saved = data
    left, right = saved["a"], saved["b"]
    for position, t in zip(positions, strengths, strict=True):
        if t:
            left = change(left, (loc[0], position), channels, 1 + t)
            right = change(right, (loc[0], position), channels, 1 - t)
    edited = saved["residual"] + post_norm(block, block.mlp.down_proj(left * right))
    states = suffix.hidden.clone()
    at = (loc[0][:, None], positions.T)
    states[at] = edited[at]
    return states


@torch.no_grad()
def evaluate_batch(probe, rows, keys, marker, channels, anchors):
    rows, last, _, _ = append_control(rows, keys, marker)
    loc = torch.arange(len(keys)), last
    places = (rows["input_ids"][..., None] == keys[:, None, :]).any(dim=-1)
    places &= torch.arange(places.shape[1]) < last[:, None]
    assert torch.all(places.sum(dim=-1) == 3)
    positions = places.nonzero()[:, 1].reshape(len(keys), 3).T
    data = source(probe, rows, keys, A)
    original = data[1].hidden
    tape = RelayTape(replace(data[1], final=last), loc)
    initial = heads(tape, original)
    relays = [prepare(tape, data, pos, channels[0], initial) for pos in positions]
    clean = initial.joined[loc].reshape_as(relays[0].other_value).double()
    mixture = prepare_mixture(relays, clean)
    rebuilt, _ = compose(relays, STRENGTHS[0], mixture)
    torch.testing.assert_close(rebuilt, clean, rtol=0, atol=2e-12)
    _, refs = trajectory(tape, original, channels, (None, None, None))
    attention = tape.suffix.records[0][0].self_attn
    results = []
    for strengths in STRENGTHS:
        states = edit_sources(data, positions, channels[0], strengths)
        live = heads(tape, states)
        actual = live.joined[loc].reshape_as(clean).double()
        actual_prob = torch.stack(
            [live.weights[loc[0], :, pos] for pos in positions], dim=-1
        ).double()
        predicted, prob = compose(relays, strengths, mixture)
        added = clean + sum(
            relay.predict(t * t)[0] - clean
            for relay, t in zip(relays, strengths, strict=True)
        )
        row = {
            "actual": actual,
            "compact": predicted,
            "additive": added,
            "prob_error": (prob - actual_prob).abs(),
        }
        # The readout audit uses the all-on and two unequal-strength interventions.
        if all(strengths):
            row["actual_score"], _ = end_scores(
                tape, states, channels, anchors, refs, live.actual
            )
            for name in ("compact", "additive"):
                joined = initial.joined.clone()
                joined[loc] = row[name].flatten(1).to(joined.dtype)
                output = attention.o_proj(joined)[loc]
                row[name + "_score"], _ = end_scores(
                    tape, states, channels, anchors, refs, output
                )
        results.append(row)
    return results


def summarize(columns):
    base = columns[0]["actual"]
    trials = []
    arms = ("compact", "additive")
    for strengths, row in zip(STRENGTHS, columns, strict=True):
        trial = {
            "strengths": strengths,
            "head_change_rms": float(
                rms((row["actual"] - base).flatten(1).norm(dim=1))
            ),
            "max_probability_error": float(row["prob_error"].max()),
        }
        for arm in arms:
            error = (row[arm] - row["actual"]).flatten(1).norm(dim=1)
            trial[arm] = {"head_error_rms": float(rms(error))}
            if "actual_score" in row:
                scores = row[arm + "_score"] - row["actual_score"]
                trial[arm].update(
                    name_margin_error_rms=float(rms(scores[:, 0])),
                    audit_error_rms=float(scores[:, 1:].square().mean().sqrt()),
                )
        if "actual_score" in row:
            trial["actual_name_margins"] = row["actual_score"][:, 0].tolist()
        trials.append(trial)
    interactions = {}
    for sources in ((0, 1), (0, 2), (1, 2), (0, 1, 2)):
        # Mixed finite contrast over the corresponding face of the factorial cube.
        corners = [
            (i, (-1) ** (len(sources) - sum(t > 0 for t in strengths)))
            for i, strengths in enumerate(STRENGTHS[:8])
            if all(strengths[j] == 0 for j in range(3) if j not in sources)
        ]
        mixed = {
            arm: sum(sign * columns[i][arm] for i, sign in corners)
            for arm in ("actual", *arms)
        }
        interactions["+".join(str(i + 1) for i in sources)] = {
            "actual_rms": float(rms(mixed["actual"].flatten(1).norm(dim=1))),
            **{
                arm + "_error_rms": float(
                    rms((mixed[arm] - mixed["actual"]).flatten(1).norm(dim=1))
                )
                for arm in arms
            },
        }
    return trials, interactions


def evaluate():
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    prior = json.loads(THREE.read_bytes())
    assert probe.revision == prior["revision"]
    channels = [torch.tensor(row) for row in prior["channels"]]
    (marker,) = probe.tokenizer.encode(".", add_special_tokens=False)
    rows, keys = quartets("test", probe.tokenizer)
    anchors = probe.head[token_ids(probe, ANCHORS)].double()
    batches = []
    for start in range(0, len(keys), BATCH):
        sample = slice(start, start + BATCH)
        batches.append(
            evaluate_batch(
                probe,
                slice_encoding(rows, sample),
                keys[sample],
                marker,
                channels,
                anchors,
            )
        )
        print(
            f"Completed {min(sample.stop, len(keys))}/{len(keys)} prompts.", flush=True
        )
    columns = [
        {key: torch.cat([batch[key] for batch in group]) for key in group[0]}
        for group in zip(*batches, strict=True)
    ]
    trials, interactions = summarize(columns)
    return {
        "format": "visuaml-local-qwen-attention-composition-v1",
        "revision": probe.revision,
        "rows": len(keys),
        "trials": trials,
        "head_interactions": interactions,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    receipt = evaluate()
    rendered = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(rendered) == json.loads(OUT.read_bytes())
        print("Reproduced all source-edit trials and finite head interactions.")
    print(json.dumps(receipt["head_interactions"], indent=2))


if __name__ == "__main__":
    main()
