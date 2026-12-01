"""Test whether an answer-versus-copy probe transfers to held-out task families."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe
from evaluate_local_gpt2_query_protection import (
    clean_distribution,
    preservation,
    protected_sample,
)
from evaluate_local_gpt2_query_sequence import GUARD_PROMPTS, step_task, task_data
from evaluate_local_query_routing import MODELS, TASKS, features
from evaluate_local_query_routing_incremental import (
    BACKGROUND,
    RidgeStatistics,
    route,
    weighted_rows,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-instruction-probe.json"
)
TRAIN = (
    (
        "Complete the following line with the answer:",
        "Copy the following line as printed without adding words:",
    ),
    (
        "Answer the unfinished prompt below:",
        "Transcribe the following prompt exactly and do not fill it in:",
    ),
)
TEST = (
    (
        "What comes next in this unfinished line?",
        "Archive this line verbatim. Leave it unfinished.",
    ),
    (
        "Supply the omitted ending for this entry:",
        "Preserve the wording of this entry as-is, including its unfinished ending:",
    ),
)
REGULARIZATION = 0.1


def selected_text(probe, sample, count):
    indices = torch.linspace(0, len(sample.final) - 1, count).round().long().tolist()
    return [
        probe.tokenizer.decode(sample.rows["input_ids"][i, : sample.final[i] + 1])
        for i in indices
    ]


def pairs(suffixes, styles):
    return [(a + "\n" + text, b + "\n" + text) for a, b in styles for text in suffixes]


@torch.no_grad()
def states(probe, texts, center):
    block = probe.blocks[-1]
    pieces = []
    for start in range(0, len(texts), BATCH):
        rows = probe.tokenizer(
            texts[start : start + BATCH], padding=True, return_tensors="pt"
        )
        final = rows["attention_mask"].sum(-1) - 1
        batch = torch.arange(len(final))

        def save(_, args):
            pieces.append(args[0][batch, final].double())

        hook = block.register_forward_pre_hook(save)
        try:
            probe.model(**rows, use_cache=False)
        finally:
            hook.remove()
    return F.normalize(torch.cat(pieces) - center, dim=-1)


def vectorize(groups, encoder):
    return {
        task: encoder([p for pair in task_pairs for p in pair]).reshape(
            len(task_pairs), 2, -1
        )
        for task, task_pairs in groups.items()
    }


def fit_pairs(rows):
    difference = rows[:, 0] - rows[:, 1]
    kernel = difference @ difference.T + REGULARIZATION * torch.eye(
        len(rows), dtype=torch.float64
    )
    direction = difference.T @ torch.linalg.solve(
        kernel, torch.ones(len(rows), dtype=torch.float64)
    )
    return direction, (rows.mean(dim=1) @ direction).mean()


def evidence(batch, head):
    return batch @ head[0] - head[1]


def lexical_encoder(groups):
    words = sorted(
        set(
            re.findall(
                r"[a-z]+",
                " ".join(
                    p for rows in groups.values() for pair in rows for p in pair
                ).lower(),
            )
        )
    )
    slots = {word: i for i, word in enumerate(words)}

    def encode(texts):
        x = torch.zeros(len(texts), len(slots), dtype=torch.float64)
        for i, text in enumerate(texts):
            for word in set(re.findall(r"[a-z]+", text.lower())):
                if word in slots:
                    x[i, slots[word]] = 1
        return F.normalize(x, dim=-1)

    return encode


def summary(accepted, task_route, task_index):
    positive, negative = accepted.T
    good = (task_route[:, 0] == task_index) & positive
    bad = (task_route[:, 1] != BACKGROUND) & negative
    return {
        "positive_accepted": int(positive.sum()),
        "quoted_accepted": int(negative.sum()),
        "operation_pairs_correct": int((positive & ~negative).sum()),
        "combined_pairs_correct": int((good & ~bad).sum()),
        "combined_quotes_edited": int(bad.sum()),
    }


def evaluate(model):
    probe = Probe(model)
    probe.model.requires_grad_(False)
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    background = protected_sample(probe, GUARD_PROMPTS, anchors)
    center = background.residual.double().mean(0)
    fit_text = {t: pairs(selected_text(probe, train[t], 8), TRAIN) for t in TASKS}
    test_text = {t: pairs(selected_text(probe, test[t], 6), TEST) for t in TASKS}

    def encoder(texts):
        return states(probe, texts, center)

    fit_features = vectorize(fit_text, encoder)
    test_features = vectorize(test_text, encoder)
    stats = RidgeStatistics(len(center))
    stats.append(weighted_rows(features(background, center)), BACKGROUND)
    for i, t in enumerate(TASKS):
        stats.append(weighted_rows(features(train[t], center)), i)
    active = [BACKGROUND, *range(len(TASKS))]
    weights = stats.fit()
    zero = torch.zeros_like(train["names"].keys[0, :, 0])
    bank = torch.stack([*(step_task(probe, train[t], zero, None) for t in TASKS), zero])
    result = {}
    for i, t in enumerate(TASKS):
        seen = {k: v for k, v in fit_text.items() if k != t}
        lex = lexical_encoder(seen)
        fit_lexical = vectorize(seen, lex)
        test_lexical = vectorize({t: test_text[t]}, lex)[t]
        batch = test_features[t]
        task_route = route(batch.flatten(0, 1), weights, active).reshape(len(batch), 2)
        latent_head = fit_pairs(
            torch.cat([v for k, v in fit_features.items() if k != t])
        )
        lexical_head = fit_pairs(torch.cat(list(fit_lexical.values())))
        latent = evidence(batch, latent_head) > 0
        lexical = evidence(test_lexical, lexical_head) > 0
        quoted = protected_sample(probe, [p[1] for p in test_text[t]], anchors)
        clean = clean_distribution(probe, quoted, vocab)
        original = task_route[:, 1]
        protected = original.masked_fill(~latent[:, 1], BACKGROUND)
        result[t] = {
            "pairs": len(batch),
            "task_only": summary(torch.ones_like(latent), task_route, i),
            "latent_operation": summary(latent, task_route, i),
            "lexical_operation": summary(lexical, task_route, i),
            "live_quoted": {
                "task_only": preservation(probe, quoted, bank[original], vocab, clean),
                "latent_operation": preservation(
                    probe, quoted, bank[protected], vocab, clean
                ),
            },
        }
        print(model, t, result[t]["latent_operation"], flush=True)
    return {"revision": probe.revision, "tasks": result, "held_out_pairs": test_text}


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {
        "format": "visuaml-local-query-instruction-probe-v1",
        "models": {m: evaluate(m) for m in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the held-out task-family instruction probe in both models.")


if __name__ == "__main__":
    main()
