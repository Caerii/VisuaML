"""Measure retention through sequential GPT-2 query updates in two task orders."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_learning import (
    live_hidden,
    loss,
    margins,
    prepare,
    prepare_rows,
)
from evaluate_local_gpt2_query_protection import (
    CALIBRATION,
    HELD_OUT,
    TOP,
    clean_distribution,
    fisher_features,
    preservation,
    protected_sample,
)

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-gpt2-query-sequence.json"
)
STEPS = 24
RADIUS = 4.0
ORDERS = (("names", "capitals", "opposites"), ("opposites", "capitals", "names"))
ARMS = ("free", "generic", "frozen", "refreshed")
# The preceding protection study included facts that are now explicit tasks.
GUARD_PROMPTS = CALIBRATION[2:]
AUDIT_PROMPTS = HELD_OUT[2:]
FACTS = {
    "capitals": {
        "train": (
            ("France", "Paris"),
            ("Italy", "Rome"),
            ("Japan", "Tokyo"),
            ("Germany", "Berlin"),
            ("Spain", "Madrid"),
            ("Russia", "Moscow"),
        ),
        "test": (
            ("Greece", "Athens"),
            ("China", "Beijing"),
            ("England", "London"),
            ("Austria", "Vienna"),
            ("Sweden", "Stockholm"),
            ("Egypt", "Cairo"),
        ),
    },
    "opposites": {
        "train": (
            ("hot", "cold"),
            ("empty", "full"),
            ("early", "late"),
            ("slow", "fast"),
            ("wet", "dry"),
            ("high", "low"),
        ),
        "test": (
            ("long", "short"),
            ("clean", "dirty"),
            ("hard", "soft"),
            ("weak", "strong"),
            ("happy", "sad"),
            ("thin", "thick"),
        ),
    },
}
TEMPLATES = {
    "capitals": {
        "train": ("The capital of {} is", "Name the capital city of {}. The answer is"),
        "test": (
            "The seat of government of {} is in the city of",
            "The city serving as the capital of {} is",
        ),
    },
    "opposites": {
        "train": ("The opposite of {} is", "Find an antonym for {}. The answer is"),
        "test": ("A word with the reverse meaning of {} is", "The antonym of {} is"),
    },
}


def task_data(probe, task, split, anchors):
    if task == "names":
        return prepare(probe, split, anchors)
    cases = FACTS[task][split]
    sentences, pairs, signs = [], [], []
    for i, (cue, word) in enumerate(cases):
        alternatives = (word, cases[(i + 1) % len(cases)][1])
        for j, template in enumerate(TEMPLATES[task][split]):
            ordered = alternatives[:: 1 if j == 0 else -1]
            encoded = [
                probe.tokenizer.encode(" " + option, add_special_tokens=False)
                for option in ordered
            ]
            if any(len(ids) != 1 for ids in encoded):
                raise ValueError(f"expected one token per candidate: {ordered}")
            sentences.append(template.format(cue))
            pairs.append([ids[0] for ids in encoded])
            signs.append(1.0 if j == 0 else -1.0)
    rows = probe.tokenizer(sentences, padding=True, return_tensors="pt")
    return prepare_rows(
        probe,
        rows,
        torch.tensor(pairs),
        torch.tensor(signs, dtype=torch.float64),
        anchors,
    )


def task_slopes(probe, sample, point):
    rows = point.expand(len(sample.labels), *point.shape).clone().requires_grad_()
    return torch.autograd.grad(margins(probe, sample, rows).sum(), rows)[0].flatten(1)


def protected_basis(features):
    matrix = torch.cat(features)
    _, values, right = torch.linalg.svd(matrix, full_matrices=False)
    return right[values > values[0] * 1e-8].T.contiguous()


def step_task(probe, sample, start, locked):
    direction = torch.zeros(start.numel(), dtype=torch.float64)
    for _ in range(STEPS):
        direction.requires_grad_()
        query = start + direction.reshape_as(start)
        value = loss(margins(probe, sample, query), sample.labels)
        gradient = torch.autograd.grad(value, direction)[0]
        with torch.no_grad():
            if locked is not None:
                gradient -= locked @ (locked.T @ gradient)
            direction = (
                direction - RADIUS * 0.15 * gradient / gradient.norm().clamp_min(1e-8)
            )
            direction *= RADIUS / direction.norm().clamp_min(RADIUS)
    if locked is not None:
        assert (locked.T @ direction).abs().max() < 1e-9
    return direction.reshape_as(start)


@torch.no_grad()
def task_score(probe, sample, step):
    hidden = live_hidden(probe, sample, step)
    raw = (hidden * sample.readout).sum(-1)
    cached = margins(probe, sample, step)
    torch.testing.assert_close(raw, cached, rtol=0, atol=3e-5)
    signed = raw * sample.labels
    return {
        "loss": float(loss(raw, sample.labels)),
        "correct": int((signed > 0).sum()),
        "mean_signed_margin": float(signed.mean()),
    }


def evaluate(model="gpt2", arms=ARMS):
    probe = Probe(model)
    probe.model.requires_grad_(False)
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in ORDERS[0]}
    test = {t: task_data(probe, t, "test", anchors) for t in ORDERS[0]}
    calibration = protected_sample(probe, GUARD_PROMPTS, anchors)
    unrelated = protected_sample(probe, AUDIT_PROMPTS, anchors)
    clean = clean_distribution(probe, unrelated, vocab)
    top = clean_distribution(probe, calibration, vocab).topk(TOP, dim=-1)
    guard = fisher_features(
        probe, calibration, vocab[top.indices], top.values.log_softmax(-1)
    )
    generic = protected_basis([guard])
    sample = train["names"]
    zero = torch.zeros(
        sample.keys.shape[1:2] + sample.keys.shape[-1:], dtype=torch.float64
    )
    baseline = {t: task_score(probe, s, zero) for t, s in test.items()}
    initial = (
        {t: task_slopes(probe, s, zero) for t, s in train.items()}
        if "frozen" in arms
        else {}
    )
    runs = {}
    for order in ORDERS:
        policies = {}
        for arm in arms:
            point = zero.clone()
            stages = []
            for i, task in enumerate(order):
                previous = order[:i]
                locked = None
                if arm != "free":
                    locked = generic
                if previous and arm == "frozen":
                    locked = protected_basis([guard, *(initial[t] for t in previous)])
                if previous and arm == "refreshed":
                    locked = protected_basis(
                        [
                            guard,
                            *(task_slopes(probe, train[t], point) for t in previous),
                        ]
                    )
                update = step_task(probe, train[task], point, locked)
                # Compare a local null prediction with the finite change on old training prompts.
                old_train = {}
                with torch.no_grad():
                    for old in previous:
                        before = margins(probe, train[old], point)
                        after = margins(probe, train[old], point + update)
                        old_train[old] = float((after - before).square().mean().sqrt())
                point = point + update
                stages.append(
                    {
                        "trained": task,
                        "update_norm": float(update.norm()),
                        "total_norm": float(point.norm()),
                        "protected_rank": 0 if locked is None else locked.shape[1],
                        "old_training_margin_movement_rms": old_train,
                        "held_out_tasks": {
                            t: task_score(probe, s, point) for t, s in test.items()
                        },
                        "unrelated": preservation(
                            probe, unrelated, point, vocab, clean
                        ),
                    }
                )
            policies[arm] = stages
        runs["/".join(order)] = policies
        print("Completed task order", order, flush=True)
    return {
        "format": f"visuaml-local-{model}-query-sequence-v1",
        "revision": probe.revision,
        "step_radius": RADIUS,
        "optimizer_steps": STEPS,
        "calibration_rank": generic.shape[1],
        "rows": {
            t: {"train": len(train[t].labels), "test": len(test[t].labels)}
            for t in train
        },
        "calibration_prompts": GUARD_PROMPTS,
        "unrelated_prompts": AUDIT_PROMPTS,
        "baseline": baseline,
        "orders": runs,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced sequential query learning in both orders.")
    for order, arms in result["orders"].items():
        for arm, stages in arms.items():
            print(
                order,
                arm,
                {t: s["loss"] for t, s in stages[-1]["held_out_tasks"].items()},
                stages[-1]["unrelated"]["mean_full_vocab_kl"],
                flush=True,
            )


if __name__ == "__main__":
    main()
