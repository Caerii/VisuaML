"""Route task-specific query edits in frozen GPT-2 and Qwen."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_learning import live_hidden
from evaluate_local_gpt2_query_protection import (
    clean_distribution,
    preservation,
    protected_sample,
)
from evaluate_local_gpt2_query_sequence import (
    AUDIT_PROMPTS,
    GUARD_PROMPTS,
    RADIUS,
    step_task,
    task_data,
    task_score,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-query-routing.json"
MODELS = ("gpt2", "qwen")
TASKS = ("names", "capitals", "opposites")
LABELS = (*TASKS, "none")
POLICIES = ("clean", "global", "oracle", "argmax", "selective")
RIDGE = 0.05
GAP = 0.10
DISTRACTORS = (
    "The word capital is written in",
    "Although the opposites exercise was finished, the child opened a",
    "There are three names on the form. To sign it, use a",
    "The capital letters on the page were printed in",
    "The opposite page has a picture of a",
    "John and Mary boarded the train shortly after",
    "An antonym dictionary belongs on the shelf next to the",
    "The museum in the capital city opens at",
    "The name on the package matches the one on the",
)


def features(sample, center):
    return F.normalize(sample.residual.double() - center, dim=-1)


def router(train, background):
    blocks = [train[t].residual.double() for t in TASKS] + [
        background.residual.double()
    ]
    center = torch.stack([x.mean(0) for x in blocks]).mean(0)
    inputs = [F.normalize(x - center, dim=-1) for x in blocks]
    weights = torch.cat(
        [
            torch.full((len(x),), len(blocks) / len(x), dtype=torch.float64)
            for x in inputs
        ]
    ).sqrt()
    x = torch.cat(inputs) * weights[:, None]
    targets = torch.repeat_interleave(
        torch.eye(len(blocks), dtype=torch.float64),
        torch.tensor([len(x) for x in inputs]),
        dim=0,
    )
    dual = x @ x.T + RIDGE * torch.eye(len(x), dtype=torch.float64)
    return center, x.T @ torch.linalg.solve(dual, targets * weights[:, None])


def routes(sample, trained):
    scores = features(sample, trained[0]) @ trained[1]
    values, classes = scores.topk(2, dim=-1)
    ordinary = classes[:, 0]
    reject = (values[:, 0] - values[:, 1]) < GAP
    return ordinary, ordinary.masked_fill(reject, len(TASKS))


def metrics(predictions, target):
    return {
        "correct_route": int((predictions == target).sum()),
        "route_counts": dict(
            zip(
                LABELS,
                torch.bincount(predictions, minlength=len(LABELS)).tolist(),
                strict=True,
            )
        ),
    }


def evaluate(alias):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    guard = protected_sample(probe, GUARD_PROMPTS, anchors)
    unrelated = {
        "standard": protected_sample(probe, AUDIT_PROMPTS, anchors),
        "keyword": protected_sample(probe, DISTRACTORS, anchors),
    }
    trained = router(train, guard)
    sample = train[TASKS[0]]
    zero = torch.zeros(
        sample.keys.shape[1:2] + sample.keys.shape[-1:], dtype=torch.float64
    )
    edits = torch.stack([step_task(probe, train[t], zero, None) for t in TASKS])
    combined = edits.sum(0)
    combined = combined * (RADIUS / combined.norm())
    bank = torch.cat((edits, zero[None]), dim=0)
    task_scores, audits = {}, {}
    for idx, (task, sample) in enumerate(test.items()):
        standard, selective = routes(sample, trained)
        shifts = (zero, combined, bank[idx], bank[standard], bank[selective])
        task_scores[task] = {
            "rows": len(sample.labels),
            "routing": {
                "argmax": metrics(standard, idx),
                "selective": metrics(selective, idx),
            },
            "policies": {
                k: task_score(probe, sample, q)
                for k, q in zip(POLICIES, shifts, strict=True)
            },
        }
    for label, sample in unrelated.items():
        baseline = clean_distribution(probe, sample, vocab)
        standard, selective = routes(sample, trained)
        shifts = (combined, bank[standard], bank[selective])
        audits[label] = {
            "rows": len(sample.final),
            "routing": {
                "argmax": metrics(standard, len(TASKS)),
                "selective": metrics(selective, len(TASKS)),
            },
            "policies": {
                k: preservation(probe, sample, q, vocab, baseline)
                for k, q in zip(("global", "argmax", "selective"), shifts, strict=True)
            },
        }
        # The oracle always leaves unrelated prompts unedited.
        untouched = torch.where(selective == len(TASKS))[0]
        if len(untouched):
            native = (
                live_hidden(probe, sample, bank[selective]) @ vocab.T
            ).log_softmax(-1)
            torch.testing.assert_close(
                native[untouched], baseline[untouched], rtol=0, atol=0
            )
    return {
        "revision": probe.revision,
        "update_norms": edits.flatten(1).norm(dim=1).tolist(),
        "global_norm": float(combined.norm()),
        "tasks": task_scores,
        "audits": audits,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    models = {}
    for model in MODELS:
        models[model] = evaluate(model)
        print("Completed", model, flush=True)
    result = {
        "format": "visuaml-local-query-routing-v1",
        "ridge": RIDGE,
        "gap": GAP,
        "keyword_prompts": DISTRACTORS,
        "models": models,
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced query routing for both pretrained architectures.")
    for model, row in models.items():
        print(
            model,
            {task: s["routing"]["selective"] for task, s in row["tasks"].items()},
            {label: s["routing"]["selective"] for label, s in row["audits"].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
