"""Test whether diverse calibration directions improve held-out GPT-2 retention."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import NAMES, Probe
from evaluate_local_gpt2_query_correction import remove_projection
from evaluate_local_gpt2_query_learning import loss, margins, prepare_rows
from evaluate_local_gpt2_query_protection import (
    TOP,
    clean_distribution,
    fisher_features,
    preservation,
    protected_sample,
)
from evaluate_local_gpt2_query_sequence import (
    AUDIT_PROMPTS,
    FACTS,
    GUARD_PROMPTS,
    ORDERS,
    OUT as SEQUENCE,
    protected_basis,
    step_task,
    task_data,
    task_score,
    task_slopes,
)

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-gpt2-query-coverage.json"
)
COUNT = 8
ARMS = ("original", "random-23", "random-47", "diverse")
PARAPHRASES = {
    "names": (
        "While {a} and {b} were at the library, {repeat} lent a book to",
        "After {a} and {b} finished lunch, {repeat} offered dessert to",
        "When {a} and {b} got off the bus, {repeat} passed the ticket to",
        "While {a} and {b} waited outside, {repeat} sent a message to",
    ),
    "capitals": (
        "For geography class, the capital city of {} is",
        "Answer the geography question. Which city is the capital of {}? It is",
        "Look at a political map. The capital of {} is marked as",
        "The question asks for the capital of {}. Write",
    ),
    "opposites": (
        "In a vocabulary quiz, the opposite of {} is",
        "If the clue is {}, give the word with the opposite meaning:",
        "The worksheet asks for an antonym of {}. Write",
        "In this pair of opposite words, {} goes with",
    ),
}


def training_bank(probe, task, anchors):
    text, pairs, signs = [], [], []

    def add(prompt, correct, distractor, flip):
        words = (distractor, correct) if flip else (correct, distractor)
        encoded = [
            probe.tokenizer.encode(" " + word, add_special_tokens=False)
            for word in words
        ]
        assert all(len(ids) == 1 for ids in encoded)
        text.append(prompt)
        pairs.append([ids[0] for ids in encoded])
        signs.append(-1.0 if flip else 1.0)

    for j, template in enumerate(PARAPHRASES[task]):
        if task == "names":
            for names in NAMES["train"]:
                for a, b in (names, names[::-1]):
                    for recipient, giver in ((a, b), (b, a)):
                        add(
                            template.format(a=a, b=b, repeat=giver),
                            recipient,
                            giver,
                            j % 2,
                        )
        else:
            items = FACTS[task]["train"]
            for i, (cue, correct) in enumerate(items):
                distractor = items[(i + j + 1) % len(items)][1]
                add(template.format(cue), correct, distractor, j % 2)
    rows = probe.tokenizer(text, padding=True, return_tensors="pt")
    return prepare_rows(
        probe,
        rows,
        torch.tensor(pairs),
        torch.tensor(signs, dtype=torch.float64),
        anchors,
    )


def pivot(rows, count):
    magnitudes = rows.norm(dim=1, keepdim=True)
    unit = rows / magnitudes.clamp_min(1e-12)
    residual = unit.clone()
    chosen = []
    for i in range(count):
        scores = magnitudes.flatten() if i == 0 else residual.norm(dim=1)
        idx = int(scores.argmax())
        norm = residual[idx].norm()
        assert norm > 1e-8
        axis = residual[idx] / norm
        residual = residual - (residual @ axis)[:, None] * axis
        chosen.append(idx)
    return torch.tensor(chosen)


def aligned_rows(rows, proposal, count):
    residual = rows.clone()
    remaining = proposal.clone()
    chosen = []
    for _ in range(count):
        norm = residual.norm(dim=1)
        unit = residual / norm[:, None].clamp_min(1e-12)
        scores = (unit @ remaining).abs().masked_fill(norm < 1e-10, -1)
        if chosen:
            scores[chosen] = -1
        idx = int(scores.argmax())
        assert norm[idx] > 1e-10
        axis = unit[idx]
        remaining -= (remaining @ axis) * axis
        residual -= (residual @ axis)[:, None] * axis
        chosen.append(idx)
    return torch.tensor(chosen)


def proposed_update(probe, sample, point, generic, arm):
    if arm == "pilot-step":
        return step_task(probe, sample, point, generic).flatten()
    if arm == "initial-step":
        origin = point.detach().clone().requires_grad_()
        value = loss(margins(probe, sample, origin), sample.labels)
        gradient = torch.autograd.grad(value, origin)[0]
        return remove_projection(-gradient.flatten(), generic)
    return None


def select(bank, arm, existing, proposal=None):
    if proposal is not None:
        return aligned_rows(
            remove_projection(bank, existing),
            remove_projection(proposal, existing),
            COUNT,
        )
    if arm == "diverse":
        return pivot(remove_projection(bank, existing), COUNT)
    if arm == "original":
        return torch.linspace(0, len(bank) - 1, COUNT).round().long()
    seed = int(arm.split("-")[1])
    return torch.randperm(len(bank), generator=torch.Generator().manual_seed(seed))[
        :COUNT
    ]


def evaluate(arms=ARMS, *, directional=False):
    probe = Probe("gpt2")
    probe.model.requires_grad_(False)
    previous = json.loads(SEQUENCE.read_bytes())
    assert previous["revision"] == probe.revision
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in ORDERS[0]}
    test = {t: task_data(probe, t, "test", anchors) for t in ORDERS[0]}
    banks = {t: training_bank(probe, t, anchors) for t in ORDERS[0]}
    calibration = protected_sample(probe, GUARD_PROMPTS, anchors)
    audit = protected_sample(probe, AUDIT_PROMPTS, anchors)
    clean = clean_distribution(probe, audit, vocab)
    top = clean_distribution(probe, calibration, vocab).topk(TOP, dim=-1)
    guard = fisher_features(
        probe, calibration, vocab[top.indices], top.values.log_softmax(-1)
    )
    generic = protected_basis([guard])
    sample = train["names"]
    zero = torch.zeros(
        sample.keys.shape[1:2] + sample.keys.shape[-1:], dtype=torch.float64
    )
    runs = {}
    for order in ORDERS:
        key = "/".join(order)
        policies = {}
        for arm in arms:
            point = zero.clone()
            stages = []
            for i, current in enumerate(order):
                older = order[:i]
                locked = generic
                constraints = [guard]
                chosen = {}
                proposal = (
                    proposed_update(probe, train[current], point, generic, arm)
                    if older
                    else None
                )
                for task in older:
                    source = train[task] if arm == "original" else banks[task]
                    options = task_slopes(probe, source, point)
                    ids = select(options, arm, locked, proposal)
                    chosen[task] = ids.tolist()
                    constraints.append(options[ids])
                    locked = protected_basis(constraints)
                assert locked.shape[1] == generic.shape[1] + COUNT * len(older)
                update = step_task(probe, train[current], point, locked)
                audit_slopes = {}
                live_drift = {}
                linear_drift = {}
                for task in older:
                    jac = task_slopes(probe, test[task], point)
                    base = remove_projection(jac, generic)
                    remain = remove_projection(jac, locked)
                    with torch.no_grad():
                        moved = margins(probe, test[task], point + update) - margins(
                            probe, test[task], point
                        )
                        live_drift[task] = float(moved.square().mean().sqrt())
                    audit_slopes[task] = float(
                        1 - remain.square().sum() / base.square().sum()
                    )
                    if directional:
                        linear_drift[task] = float(
                            (jac @ update.flatten()).square().mean().sqrt()
                        )
                point += update
                stage = {
                    "trained": current,
                    "update_norm": float(update.norm()),
                    "protected_rank": locked.shape[1],
                    "selected_rows": chosen,
                    "held_out_slope_energy_covered": audit_slopes,
                    "held_out_margin_movement_rms": live_drift,
                    "held_out_tasks": {
                        t: task_score(probe, task, point) for t, task in test.items()
                    },
                    "unrelated": preservation(probe, audit, point, vocab, clean),
                }
                if directional:
                    stage["held_out_linear_margin_movement_rms"] = linear_drift
                    if proposal is not None:
                        stage["proposal_squared_norm_removed"] = float(
                            (locked.T @ proposal).square().sum()
                            / proposal.square().sum()
                        )
                if i == 0:
                    old = previous["orders"][key]["generic"][0]
                    assert (
                        stage["held_out_tasks"] == old["held_out_tasks"]
                        and stage["unrelated"] == old["unrelated"]
                    )
                stages.append(stage)
            policies[arm] = stages
        runs[key] = policies
        print("Completed", key, flush=True)
    return {
        "format": "visuaml-local-gpt2-query-coverage-v1",
        "revision": probe.revision,
        "selected_per_previous_task": COUNT,
        "generic_rank": generic.shape[1],
        "bank_rows": {t: len(s.labels) for t, s in banks.items()},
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
        print("Reproduced the GPT-2 calibration coverage experiment.")
    for order, arms in result["orders"].items():
        for arm, stages in arms.items():
            print(
                order,
                arm,
                stages[-1]["held_out_slope_energy_covered"],
                stages[-1]["held_out_margin_movement_rms"],
                flush=True,
            )


if __name__ == "__main__":
    main()
