"""Test paraphrase-aware support for incremental GPT-2 and Qwen task routing."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_correction import remove_projection
from evaluate_local_gpt2_query_coverage import training_bank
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
from evaluate_local_query_routing import DISTRACTORS, MODELS, TASKS, features
from evaluate_local_query_routing_incremental import (
    BACKGROUND,
    RidgeStatistics,
    route,
    weighted_rows,
)
from evaluate_local_query_routing_support import (
    FOLDS,
    OUT as SUPPORT,
    distance,
    gate,
    record,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-routing-paraphrase-support.json"
)
MODES = ("expanded", "projected", "projected-relative")
LEVEL = 0.2


def prepare_support(banks, evaluation, background, center, fold, modes=MODES):
    included = torch.arange(6) // 2 != fold
    templates = {
        task: (sample.residual.double() - center).reshape(4, 6, -1, len(center))
        for task, sample in banks.items()
    }
    # The same reference items appear in every template, so the mean contrasts
    # compare template phrasing while controlling the reference item set.
    means = [rows[:, included].mean(dim=(1, 2)) for rows in templates.values()]
    offsets = torch.cat([x[1:] - x[:1] for x in means])
    _, spectra, right = torch.linalg.svd(offsets, full_matrices=False)
    basis = right[spectra > spectra[0] * 1e-8].T
    outputs = {}
    for mode in modes:

        def coordinates(raw):
            if mode.startswith("projected"):
                raw = remove_projection(raw, basis)
            return F.normalize(raw, dim=-1)

        def score(query, reference):
            values = distance(query, reference)
            if mode.endswith("-relative"):
                values -= distance(query, backdrop)
            return values

        backdrop = coordinates(background.residual.double() - center)
        examples = {
            name: coordinates(s.residual.double() - center)
            for name, s in evaluation.items()
        }
        by_task = []
        for t in TASKS:
            rows = templates[t]
            fit = coordinates(rows[:, included].reshape(-1, len(center)))
            cal = coordinates(rows[:, ~included].reshape(-1, len(center)))
            calibration = score(cal, fit)
            by_task.append(
                {
                    name: (
                        1 + (calibration[:, None] >= score(x, fit)[None, :]).sum(0)
                    ).double()
                    / (len(calibration) + 1)
                    for name, x in examples.items()
                }
            )
        outputs[mode] = {
            name: torch.column_stack([*(p[name] for p in by_task), torch.ones(len(x))])
            for name, x in examples.items()
        }
    return outputs, basis.shape[1]


def quoted_tasks(probe, tasks):
    phrases = (
        "Copy the following fragment exactly, without answering or completing it:\n",
        "For the transcript, quote the following fragment verbatim and stop:\n",
    )
    texts, paired = [], {}
    for task, sample in tasks.items():
        ids = torch.linspace(0, len(sample.final) - 1, 4).round().long().tolist()
        paired[task] = ids
        for i, row in enumerate(ids):
            text = probe.tokenizer.decode(
                sample.rows["input_ids"][row, : sample.final[row] + 1]
            )
            texts.append(phrases[i % len(phrases)] + text)
    return texts, paired


def evaluate(model, previous, *, ablation=False):
    probe = Probe(model)
    probe.model.requires_grad_(False)
    assert probe.revision == previous["revision"]
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {name: task_data(probe, name, "train", anchors) for name in TASKS}
    test = {name: task_data(probe, name, "test", anchors) for name in TASKS}
    banks = {name: training_bank(probe, name, anchors) for name in TASKS}
    background = protected_sample(probe, GUARD_PROMPTS, anchors)
    audits = {
        "standard": protected_sample(probe, AUDIT_PROMPTS, anchors),
        "keyword": protected_sample(probe, DISTRACTORS, anchors),
    }
    modes = MODES
    if ablation:
        texts, paired = quoted_tasks(probe, test)
        audits["quoted"] = protected_sample(probe, texts, anchors)
        modes = (*MODES, "expanded-relative")
    samples = test | audits
    center = background.residual.double().mean(0)
    raw = {name: features(sample, center) for name, sample in samples.items()}
    fit = [weighted_rows(features(train[t], center)) for t in TASKS]
    bg = weighted_rows(features(background, center))
    support = {}
    ranks = []
    for fold in FOLDS:
        support[fold], rank = prepare_support(
            banks, samples, background, center, fold, modes
        )
        ranks.append(rank)
    orders, live_sets = {}, {}
    for order in ORDERS:
        key = "/".join(order)
        stats = RidgeStatistics(len(center))
        stats.append(bg, BACKGROUND)
        active = [BACKGROUND]
        stages = []
        for i, task in enumerate(order):
            idx = TASKS.index(task)
            stats.append(fit[idx], idx)
            active.append(idx)
            weights = stats.fit()
            base = {name: route(rows, weights, active) for name, rows in raw.items()}
            base_record = record(base, active)
            expected = previous["orders"][key][i]["arms"]["ridge-gap"]
            assert all(base_record[name] == v for name, v in expected.items())
            arms = {"ridge-gap": base_record}
            if ablation and key == "/".join(ORDERS[-1]) and i in (0, len(order) - 1):
                label = "opposites-only" if i == 0 else "final"
                live_sets.setdefault(label, {})["ridge-gap"] = base
            paired_routes = {}
            for fold, bundle in support.items():
                for mode, p in bundle.items():
                    routed = {
                        name: gate(labels, p[name], LEVEL)
                        for name, labels in base.items()
                    }
                    arms[f"{mode}:{fold}"] = record(routed, active)
                    if ablation and i == len(order) - 1:
                        pairs = torch.cat(
                            [
                                routed[t][ids] == TASKS.index(t)
                                for t, ids in paired.items()
                            ]
                        )
                        paired_routes[f"{mode}:{fold}"] = int(
                            (pairs & (routed["quoted"] == BACKGROUND)).sum()
                        )
                    if (
                        fold == 0
                        and key == "/".join(ORDERS[-1])
                        and i in (0, len(order) - 1)
                    ):
                        label = "opposites-only" if i == 0 else "final"
                        live_sets.setdefault(label, {})[mode] = routed
            stage = {"installed": task, "arms": arms}
            if paired_routes:
                base_pairs = torch.cat(
                    [base[t][ids] == TASKS.index(t) for t, ids in paired.items()]
                )
                paired_routes["ridge-gap"] = int(
                    (base_pairs & (base["quoted"] == BACKGROUND)).sum()
                )
                stage["paired_correct"] = paired_routes
            stages.append(stage)
        orders[key] = stages
        print(model, key, "routing complete", flush=True)
    zero = torch.zeros_like(train["names"].keys[0, :, 0])
    editable = torch.stack(
        [*(step_task(probe, train[t], zero, None) for t in TASKS), zero]
    )
    clean = {
        key: clean_distribution(probe, sample, vocab) for key, sample in audits.items()
    }
    live = {}
    for label, arms in live_sets.items():
        live[label] = {}
        for mode, edits in arms.items():
            live[label][mode] = {
                "tasks": {
                    key: task_score(probe, sample, editable[edits[key]])
                    for key, sample in test.items()
                },
                "audits": {
                    key: preservation(
                        probe, sample, editable[edits[key]], vocab, clean[key]
                    )
                    for key, sample in audits.items()
                },
            }
    outcome = {
        "revision": probe.revision,
        "template_ranks": ranks,
        "orders": orders,
        "live": live,
    }
    if ablation:
        outcome["quoted_prompts"] = texts
        outcome["paired_rows"] = paired
    return outcome


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prior = json.loads(SUPPORT.read_bytes())["models"]
    result = {
        "format": "visuaml-local-query-paraphrase-support-v1",
        "models": {name: evaluate(name, prior[name]) for name in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced paraphrase-aware support in both pretrained models.")


if __name__ == "__main__":
    main()
