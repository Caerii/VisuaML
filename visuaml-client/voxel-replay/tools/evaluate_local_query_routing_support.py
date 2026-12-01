"""Audit class-conditional support gates for incremental query routing."""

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
from evaluate_local_query_routing import DISTRACTORS, MODELS, TASKS, features, metrics
from evaluate_local_query_routing_incremental import (
    BACKGROUND,
    OUT as PRIOR,
    RidgeStatistics,
    route,
    weighted_rows,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-routing-support.json"
)
FOLDS = (0, 1, 2)
LEVELS = (0.2, 0.4)
ARM = "support:0:0.2"


def distance(rows, reference):
    # Angular nearest-neighbor support in frozen centered residual coordinates.
    return 1 - (rows @ reference.T).amax(dim=1)


def support_pvalues(train, samples, fold):
    per_task = []
    for t in TASKS:
        rows = train[t]
        assert len(rows) % 6 == 0
        groups = torch.arange(6).repeat_interleave(len(rows) // 6)
        calibration = (groups // 2) == fold
        reference = rows[~calibration]
        controls = distance(rows[calibration], reference)
        p = {}
        for name, candidate in samples.items():
            score = distance(candidate, reference)
            count = (controls[:, None] >= score[None, :]).sum(0)
            p[name] = (1 + count).double() / (len(controls) + 1)
        per_task.append(p)
    return {
        name: torch.column_stack([*(p[name] for p in per_task), torch.ones(len(rows))])
        for name, rows in samples.items()
    }


def gate(base, p, level):
    confidence = p[torch.arange(len(base)), base]
    return base.masked_fill(confidence <= level, BACKGROUND)


def record(predictions, active):
    return {
        name: metrics(
            labels,
            TASKS.index(name)
            if name in TASKS and TASKS.index(name) in active
            else BACKGROUND,
        )
        for name, labels in predictions.items()
    }


def evaluate(model, prior):
    probe = Probe(model)
    probe.model.requires_grad_(False)
    assert prior["revision"] == probe.revision
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    background = protected_sample(probe, GUARD_PROMPTS, anchors)
    audits = {
        "standard": protected_sample(probe, AUDIT_PROMPTS, anchors),
        "keyword": protected_sample(probe, DISTRACTORS, anchors),
    }
    center = background.residual.double().mean(0)
    support_train = {name: features(sample, center) for name, sample in train.items()}
    eval_rows = {
        name: features(sample, center) for name, sample in (test | audits).items()
    }
    support = {fold: support_pvalues(support_train, eval_rows, fold) for fold in FOLDS}
    groups = [weighted_rows(support_train[t]) for t in TASKS]
    bg = weighted_rows(features(background, center))
    orders, live_sets = {}, {}
    for order in ORDERS:
        key = "/".join(order)
        stats = RidgeStatistics(len(center))
        stats.append(bg, BACKGROUND)
        active = [BACKGROUND]
        stages = []
        for i, current in enumerate(order):
            idx = TASKS.index(current)
            active.append(idx)
            stats.append(groups[idx], idx)
            weights = stats.fit()
            base = {
                name: route(rows, weights, active) for name, rows in eval_rows.items()
            }
            basal = record(base, active)
            old = prior["orders"][key][i]["statistics"]
            assert all(
                all(z[k] == v for k, v in basal[name].items())
                for name, z in old.items()
            )
            arms = {"ridge-gap": basal}
            for fold, sets in support.items():
                for level in LEVELS:
                    applied = {
                        name: gate(labels, sets[name], level)
                        for name, labels in base.items()
                    }
                    tag = f"support:{fold}:{level}"
                    arms[tag] = record(applied, active)
                    if tag == ARM and (
                        i == len(order) - 1 or key == "/".join(ORDERS[-1]) and i == 0
                    ):
                        label = "final" if i == len(order) - 1 else "opposites-only"
                        if label in live_sets:
                            assert all(
                                torch.equal(v, live_sets[label][1][k])
                                for k, v in applied.items()
                            )
                        live_sets[label] = (base, applied)
            stages.append({"installed": current, "arms": arms})
        orders[key] = stages
        print(model, key, "routing complete", flush=True)
    sample = train[TASKS[0]]
    zero = torch.zeros(
        sample.keys.shape[1:2] + sample.keys.shape[-1:], dtype=torch.float64
    )
    bank = torch.stack([*(step_task(probe, train[t], zero, None) for t in TASKS), zero])
    untouched = {
        name: clean_distribution(probe, sample, vocab)
        for name, sample in audits.items()
    }
    live = {}
    for label, variants in live_sets.items():
        live[label] = {}
        for policy, predictions in zip(("ridge-gap", ARM), variants, strict=True):
            live[label][policy] = {
                "tasks": {
                    t: task_score(probe, s, bank[predictions[t]])
                    for t, s in test.items()
                },
                "audits": {
                    a: preservation(probe, s, bank[predictions[a]], vocab, untouched[a])
                    for a, s in audits.items()
                },
            }
    return {"revision": probe.revision, "orders": orders, "live": live}


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prior = json.loads(PRIOR.read_bytes())
    result = {
        "format": "visuaml-local-query-routing-support-v1",
        "audited_policy": ARM,
        "models": {model: evaluate(model, prior["models"][model]) for model in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the open-set routing evaluation.")


if __name__ == "__main__":
    main()
