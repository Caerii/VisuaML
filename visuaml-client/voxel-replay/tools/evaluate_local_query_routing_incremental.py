"""Install query routes incrementally with replay-free ridge statistics."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_protection import (
    clean_distribution,
    preservation,
    protected_sample,
)
from evaluate_local_gpt2_query_sequence import (
    AUDIT_PROMPTS,
    GUARD_PROMPTS,
    ORDERS,
    step_task,
    task_data,
    task_score,
)
from evaluate_local_query_routing import (
    DISTRACTORS,
    GAP,
    LABELS,
    MODELS,
    RIDGE,
    TASKS,
    features,
    metrics,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-routing-incremental.json"
)
BACKGROUND = len(TASKS)
POLICIES = ("statistics", "independent")


class RidgeStatistics:
    def __init__(self, dimension):
        self.gram = RIDGE * torch.eye(dimension, dtype=torch.float64)
        self.targets = torch.zeros(dimension, len(LABELS), dtype=torch.float64)

    def append(self, rows, label):
        self.gram += rows.T @ rows
        self.targets[:, label] += rows.sum(0) * class_weight(len(rows))

    def fit(self):
        return torch.cholesky_solve(self.targets, torch.linalg.cholesky(self.gram))


def class_weight(count):
    return (len(LABELS) / count) ** 0.5


def weighted_rows(rows):
    return rows * class_weight(len(rows))


def batch_fit(groups, active):
    rows = torch.cat([groups[i] for i in active])
    labels = torch.repeat_interleave(
        torch.tensor(active), torch.tensor([len(groups[i]) for i in active])
    )
    weights = torch.cat(
        [
            torch.full(
                (len(groups[i]),),
                (len(LABELS) / len(groups[i])) ** 0.5,
                dtype=torch.float64,
            )
            for i in active
        ]
    )
    desired = torch.eye(len(LABELS), dtype=torch.float64)[labels] * weights[:, None]
    kernel = rows @ rows.T + RIDGE * torch.eye(len(rows), dtype=torch.float64)
    return rows.T @ torch.linalg.solve(kernel, desired)


def independent_slots(groups):
    background = groups[BACKGROUND]
    heads = []
    for group in groups[:-1]:
        rows = torch.cat((group, background))
        targets = torch.cat(
            (
                torch.full(
                    (len(group),),
                    (len(LABELS) / len(group)) ** 0.5,
                    dtype=torch.float64,
                ),
                torch.full(
                    (len(background),),
                    -((len(LABELS) / len(background)) ** 0.5),
                    dtype=torch.float64,
                ),
            )
        )
        kernel = rows @ rows.T + RIDGE * torch.eye(len(rows), dtype=torch.float64)
        heads.append(rows.T @ torch.linalg.solve(kernel, targets))
    return torch.column_stack([*heads, torch.zeros_like(heads[0])])


def route(x, weights, active):
    values, position = (x @ weights[:, active]).topk(2, dim=-1)
    chosen = torch.tensor(active)[position[:, 0]]
    return chosen.masked_fill(values[:, 0] - values[:, 1] < GAP, BACKGROUND)


def assess(features_by_set, weights, active, prior):
    output, audited = {}, {}
    for name, rows in features_by_set.items():
        is_task = name in TASKS
        idx = TASKS.index(name) if is_task else BACKGROUND
        target = idx if idx in active else BACKGROUND
        predictions = route(rows, weights, active)
        record = metrics(predictions, target)
        if name in prior and idx in active:
            before = prior[name]
            record["lost_correct_routes"] = int(
                ((before == idx) & (predictions != idx)).sum()
            )
        output[name] = record
        audited[name] = predictions
    return output, audited


def evaluate(model):
    probe = Probe(model)
    probe.model.requires_grad_(False)
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {name: task_data(probe, name, "train", anchors) for name in TASKS}
    test = {name: task_data(probe, name, "test", anchors) for name in TASKS}
    background = protected_sample(probe, GUARD_PROMPTS, anchors)
    audits = {
        "standard": protected_sample(probe, AUDIT_PROMPTS, anchors),
        "keyword": protected_sample(probe, DISTRACTORS, anchors),
    }
    origin = background.residual.double().mean(0)
    groups = [
        weighted_rows(features(sample, origin))
        for sample in (*train.values(), background)
    ]
    x = {name: features(sample, origin) for name, sample in (test | audits).items()}
    independent = independent_slots(groups)
    runs, finals = {}, {}
    maximum = 0.0
    for order in ORDERS:
        memory = RidgeStatistics(len(origin))
        memory.append(groups[BACKGROUND], BACKGROUND)
        active = [BACKGROUND]
        prior = {k: {} for k in POLICIES}
        stages = []
        for name in order:
            idx = TASKS.index(name)
            active.append(idx)
            memory.append(groups[idx], idx)
            actual = memory.fit()
            direct = batch_fit(groups, active)
            torch.testing.assert_close(actual, direct, rtol=0, atol=3e-12)
            maximum = max(maximum, float((actual - direct).abs().max()))
            stage = {"installed": name}
            for policy, weights in zip(POLICIES, (actual, independent), strict=True):
                stage[policy], prior[policy] = assess(x, weights, active, prior[policy])
            stages.append(stage)
        runs["/".join(order)] = stages
        if finals:
            for arm in POLICIES:
                assert all(
                    torch.equal(v, prior[arm][k]) for k, v in finals[arm].items()
                )
        finals = prior
        print("Installed", model, order, flush=True)
    sample = train[TASKS[0]]
    zero = torch.zeros(
        sample.keys.shape[1:2] + sample.keys.shape[-1:], dtype=torch.float64
    )
    bank = torch.stack(
        [*(step_task(probe, s, zero, None) for s in train.values()), zero]
    )
    measured = {}
    for arm, routed in finals.items():
        measured[arm] = {
            "tasks": {
                name: task_score(probe, sample, bank[routed[name]])
                for name, sample in test.items()
            },
            "audits": {
                name: preservation(
                    probe,
                    sample,
                    bank[routed[name]],
                    vocab,
                    clean_distribution(probe, sample, vocab),
                )
                for name, sample in audits.items()
            },
        }
    return {
        "revision": probe.revision,
        "dimension": len(origin),
        "state_scalars": len(origin) ** 2 + len(origin) * len(LABELS),
        "max_difference_from_batch_fit": maximum,
        "orders": runs,
        "final_live": measured,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {
        "format": "visuaml-local-query-routing-incremental-v1",
        "models": {model: evaluate(model) for model in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced incremental query routing in both architectures.")


if __name__ == "__main__":
    main()
