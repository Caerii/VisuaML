"""Enroll two new task families and audit selective edits in local GPT-2 and Qwen."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_learning import live_hidden, prepare_rows
from evaluate_local_gpt2_query_protection import (
    clean_distribution,
    preservation,
    protected_sample,
)
from evaluate_local_gpt2_query_sequence import (
    AUDIT_PROMPTS,
    GUARD_PROMPTS,
    step_task,
    task_data,
    task_score,
)
from evaluate_local_query_instruction_probe import (
    TRAIN,
    pairs,
)
from evaluate_local_query_routing import MODELS, TASKS, features, router, routes
from motif_index import (
    MotifIndex,
    QUERY_INSTRUCTION_PROBE_SIGNATURE,
    QUERY_ROUTING_SIGNATURE,
    QUERY_SEQUENCE_SIGNATURE,
    load_catalog,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-motif-continual-learning.json"
)
NEW = ("addition", "successor")
NO_EDIT = 3
SLOTS = {"addition": 4, "successor": 5}
EDIT_STEPS = 3
NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
FORMS = {
    "addition": (
        ("What is {} plus {}? The result is", "Add {} and {}. The sum is"),
        ("Compute the total of {} and {}. It is", "Put {} and {} together to get"),
    ),
    "successor": (
        ("What number follows {}? The answer is", "The next integer after {} is"),
        (
            "Which integer comes immediately after {}? It is",
            "Advance one step from {} to",
        ),
    ),
}
QUOTED = "Preserve this text exactly as written, including its unfinished ending:\n"


def arithmetic(probe, task, split, anchors):
    test = int(split == "test")
    nums = range(2 + test * 7, 8 + test * 7)
    text, keys, labels, correct = [], [], [], []
    for i, a in enumerate(nums):
        b = 2 + i % 4
        answer = a + b if task == "addition" else a + 1
        args = (a, b) if task == "addition" else (a,)
        for j, form in enumerate(FORMS[task][test]):
            words = [f" {NUMBER_WORDS[n]}" for n in (answer, answer + 1)]
            if j:
                words.reverse()
            tokens = [
                probe.tokenizer.encode(s, add_special_tokens=False) for s in words
            ]
            assert all(len(s) == 1 for s in tokens)
            instruction = "Spell out the number. " if test else "Answer in words. "
            text.append(instruction + form.format(*args))
            keys.append([s[0] for s in tokens])
            labels.append(1.0 if not j else -1.0)
            correct.append(tokens[j][0])
    rows = probe.tokenizer(text, padding=True, return_tensors="pt")
    sample = prepare_rows(
        probe, rows, torch.tensor(keys), torch.tensor(labels), anchors
    )
    return sample, text, torch.tensor(correct)


def fit_gate(positives, negatives):
    rows = torch.cat(
        (positives / len(positives) ** 0.5, negatives / len(negatives) ** 0.5)
    )
    label = torch.cat(
        (
            torch.ones(len(positives)) / len(positives) ** 0.5,
            -torch.ones(len(negatives)) / len(negatives) ** 0.5,
        )
    ).double()
    gram = rows @ rows.T + 0.05 * torch.eye(len(rows), dtype=torch.float64)
    direction = rows.T @ torch.linalg.solve(gram, label)
    # Set the floor using only enrolled-task and background negatives.
    return direction, float((negatives @ direction).max())


def score_gate(rows, gate):
    return rows @ gate[0] - gate[1]


def apply_gates(sample, base, center, gates):
    pred = base.clone()
    if gates:
        scores = torch.column_stack(
            [score_gate(features(sample, center), h) for h in gates]
        )
        value, chosen = scores.max(dim=1)
        pred[value > 0] = chosen[value > 0] + len(TASKS) + 1
    return pred


@torch.no_grad()
def greedy(probe, sample, edit, correct):
    rows = {k: v.clone() for k, v in sample.rows.items()}
    source = sample.final
    batch = torch.arange(len(source))
    block = probe.blocks[-1]
    port = block.self_attn.q_proj if hasattr(block, "self_attn") else block.attn.c_attn
    width = edit.shape[-2] * edit.shape[-1]

    def hook(_, _args, value):
        out = value.clone()
        out[batch, source, :width] += edit.flatten(start_dim=-2).float()
        return out

    generated = []
    with ExitStack() as stack:
        handle = port.register_forward_hook(hook)
        stack.callback(handle.remove)
        for step in range(EDIT_STEPS):
            current = source + step
            out = probe.model(**rows, use_cache=False).last_hidden_state[batch, current]
            next_token = (out @ probe.head.T).argmax(-1)
            generated.append(next_token)
            rows["input_ids"] = F.pad(
                rows["input_ids"], (0, 1), value=probe.tokenizer.pad_token_id
            )
            rows["attention_mask"] = F.pad(rows["attention_mask"], (0, 1))
            rows["input_ids"][batch, current + 1] = next_token
            rows["attention_mask"][batch, current + 1] = 1
    tokens = torch.stack(generated, dim=1)
    return {
        "first_token_exact": int((tokens[:, 0] == correct).sum()),
        "token_ids": tokens.tolist(),
        "completions": probe.tokenizer.batch_decode(tokens, skip_special_tokens=False),
    }


def records_for(index, model):
    local = index.find(signature=QUERY_ROUTING_SIGNATURE, tags=(f"model:{model}",))
    history = index.find(signature=QUERY_SEQUENCE_SIGNATURE, tags=(f"model:{model}",))
    operation = index.find(
        signature=QUERY_INSTRUCTION_PROBE_SIGNATURE, tags=(f"model:{model}",)
    )
    assert len(local) == len(history) == len(operation) == 1
    return [local[0].key, history[0].key, operation[0].key]


def evaluate(model, index):
    motifs = records_for(index, model)
    probe = Probe(model)
    probe.model.requires_grad_(False)
    vocabulary = probe.head.double()
    anchors = vocabulary[token_ids(probe, ANCHORS)]
    seen = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    old = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    guard = protected_sample(probe, GUARD_PROMPTS, anchors)
    audit = protected_sample(probe, AUDIT_PROMPTS, anchors)
    center = guard.residual.double().mean(0)
    old_route = router(seen, guard)
    novel_train = {t: arithmetic(probe, t, "train", anchors) for t in NEW}
    novel_test = {t: arithmetic(probe, t, "test", anchors) for t in NEW}
    quotes = {
        t: protected_sample(probe, [QUOTED + s for s in v[1]], anchors)
        for t, v in novel_test.items()
    }
    zero = torch.zeros_like(guard.keys[0, :, 0])
    bank = torch.stack(
        [
            *(step_task(probe, s, zero, None) for s in seen.values()),
            zero,
            *(zero for _ in NEW),
        ]
    )
    pool = (
        old
        | {t: s[0] for t, s in novel_test.items()}
        | {"unrelated": audit}
        | {f"quote-{t}": s for t, s in quotes.items()}
    )
    base = {t: routes(s, old_route)[1] for t, s in pool.items()}
    prior_train = [features(s, center) for s in seen.values()] + [
        features(guard, center)
    ]
    live_clean = {t: live_hidden(probe, s, bank[base[t]]) for t, s in old.items()}
    reference = {
        t: clean_distribution(probe, s, vocabulary)
        for t, s in pool.items()
        if t not in old and t not in NEW
    }
    stages, gates, controls = [], [], []
    enrolled_state = {"topic-only": {}, "motif": {}}
    for stage, task in enumerate(NEW):
        sample, text, _ = novel_train[task]
        bank[SLOTS[task]] = step_task(probe, sample, zero, None)
        positive = features(sample, center)
        training_quotes = [negative for _, negative in pairs(text, TRAIN)]
        quote_features = features(
            protected_sample(probe, training_quotes, anchors), center
        )
        controls.append(fit_gate(positive, torch.cat(prior_train)))
        gates.append(fit_gate(positive, torch.cat([*prior_train, quote_features])))
        prior_train.append(positive)
        policies = {}
        for arm, fitted in (("topic-only", controls), ("motif", gates)):
            decisions = {
                t: apply_gates(s, base[t], center, fitted) for t, s in pool.items()
            }
            old_counts = {}
            for name, s in old.items():
                actual = live_hidden(probe, s, bank[decisions[name]])
                exact = (actual == live_clean[name]).all(-1)
                old_counts[name] = {
                    "unchanged_rows": int(exact.sum()),
                    "total": len(exact),
                    "route_changes": int((decisions[name] != base[name]).sum()),
                    "live": task_score(probe, s, bank[decisions[name]]),
                }
            retained = {}
            for name in NEW[: stage + 1]:
                hidden = live_hidden(probe, pool[name], bank[decisions[name]])
                previous = enrolled_state[arm].setdefault(name, hidden)
                retained[name] = int((hidden == previous).all(-1).sum())
            policies[arm] = {
                "old": old_counts,
                "enrolled_unchanged_rows": retained,
                "new": {
                    t: {
                        "selected": int((decisions[t] == SLOTS[t]).sum()),
                        "wrong_new_edits": int(
                            (
                                (decisions[t] > NO_EDIT) & (decisions[t] != SLOTS[t])
                            ).sum()
                        ),
                        "total": len(decisions[t]),
                        "live": task_score(probe, pool[t], bank[decisions[t]]),
                    }
                    for t in NEW
                },
                "audits": {
                    t: {
                        "new_edits": int((decisions[t] > NO_EDIT).sum()),
                        "total_edits": int((decisions[t] != NO_EDIT).sum()),
                        "live": preservation(
                            probe, pool[t], bank[decisions[t]], vocabulary, ref
                        ),
                    }
                    for t, ref in reference.items()
                },
            }
        stages.append({"enrolled": task, "policies": policies})
        print(
            model,
            task,
            {
                arm: {t: v["selected"] for t, v in row["new"].items()}
                for arm, row in policies.items()
            },
            flush=True,
        )
    generation = {}
    for task, (sample, _, correct) in novel_test.items():
        selected = apply_gates(sample, base[task], center, gates)
        generation[task] = {
            "clean": greedy(
                probe, sample, bank[NO_EDIT].expand(len(correct), -1, -1), correct
            ),
            "motif": greedy(probe, sample, bank[selected], correct),
            "oracle": greedy(
                probe, sample, bank[SLOTS[task]].expand(len(correct), -1, -1), correct
            ),
        }
    return {
        "revision": probe.revision,
        "motifs": motifs,
        "stages": stages,
        "generation": generation,
        "new_clean": {t: task_score(probe, s[0], zero) for t, s in novel_test.items()},
        "new_oracle": {
            t: task_score(probe, s[0], bank[SLOTS[t]]) for t, s in novel_test.items()
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = MotifIndex(load_catalog())
    r = {
        "format": "visuaml-local-motif-continual-v1",
        "generated_tokens": EDIT_STEPS,
        "models": {m: evaluate(m, index) for m in MODELS},
    }
    rendered = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the local motif-guided enrollment and generation results.")


if __name__ == "__main__":
    main()
