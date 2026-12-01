"""Test output-aware edits before evaluating selective enrollment."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_learning import live_hidden
from evaluate_local_gpt2_query_protection import protected_sample
from evaluate_local_gpt2_query_sequence import (
    AUDIT_PROMPTS,
    GUARD_PROMPTS,
    step_task,
    task_data,
)
from evaluate_local_motif_continual_learning import records_for
from evaluate_local_query_routing import MODELS, TASKS, router, routes
from motif_index import MotifIndex, load_catalog

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-output-aware-continual.json"
)
FAMILIES = ("Harbor support", "Summit release")
CODES = ("copper", "maple", "violet")
MAPS = ((0, 1, 2), (2, 0, 1))
GAINS = (4, 8, 16, 32, 64)
BODIES = {
    "train": (
        "Policy {task}. The ticket category is {item}.",
        "A record for {task} has the type {item}.",
        "For the {task} procedure, this is a {item} case.",
        "Service policy: {task}. Report class: {item}.",
    ),
    "dev": (
        "Review queue {task} received a {item} report.",
        "The {task} checklist labels this incident {item}.",
        "Policy in force is {task}. The issue concerns {item}.",
    ),
    "test": (
        "The ticket was submitted to {task} and tagged {item}.",
        "The handbook entry for {task} applies to this {item} request.",
        "Queue name: {task}. Case classification: {item}.",
        "A {item} alert came in under the {task} policy.",
    ),
}
ITEMS = ("billing", "login", "crash")
OPEN = (
    "Send this case to the appropriate queue:\n",
    "File this excerpt verbatim without filling in the answer:\n",
)
UNKNOWN = "Meadow intake"


@dataclass
class Batch:
    inputs: dict
    final: torch.Tensor
    features: torch.Tensor
    hidden: torch.Tensor


@dataclass
class Payload:
    predictor: torch.Tensor
    lift: torch.Tensor
    gain: int

    def delta(self, features):
        return self.gain * (features @ self.predictor @ self.lift).float()


def prompts(family, split, quote=False, natural=False):
    if natural:
        prefix = OPEN[quote]
    else:
        prefix = "Action: quote\n" if quote else "Action: route\n"
    return [
        prefix + form.format(task=family, item=item) + "\nResponse code:"
        for form in BODIES[split]
        for item in ITEMS
    ]


def targets(slot, split):
    return torch.tensor(MAPS[slot]).repeat(len(BODIES[split]))


@torch.no_grad()
def encode(probe, texts):
    inputs = dict(probe.tokenizer(texts, padding=True, return_tensors="pt"))
    final = inputs["attention_mask"].sum(-1) - 1
    batch = torch.arange(len(final))
    states = probe.model(**inputs, use_cache=False, output_hidden_states=True)
    mask = inputs["attention_mask"].unsqueeze(-1)
    early = states.hidden_states[1]
    pooled = (early * mask).sum(1) / mask.sum(1)
    prefix_mask = mask[:, :8]
    prefix = (early[:, :8] * prefix_mask).sum(1) / prefix_mask.sum(1)
    hidden = states.last_hidden_state[batch, final]
    packed = torch.cat(
        [F.normalize(x.double(), dim=-1) for x in (pooled, prefix, hidden)], dim=-1
    )
    return Batch(inputs, final, F.normalize(packed, dim=-1), hidden)


def ridge(x, y):
    gram = x @ x.T + 0.02 * torch.eye(len(x), dtype=x.dtype)
    return x.T @ torch.linalg.solve(gram, y.double())


def detector(positive, negative):
    groups = (positive, negative)
    scaled = [g / len(g) ** 0.5 for g in groups]
    labels = torch.cat(
        [
            torch.full((len(g),), (-1.0) ** i / len(g) ** 0.5)
            for i, g in enumerate(groups)
        ]
    )
    return ridge(torch.cat(scaled), labels)


def calibrate_gate(w, pos, neg):
    scores = torch.cat((pos @ w, neg @ w)).sort().values
    cutoffs = torch.cat((scores[:1] - 1, (scores[:-1] + scores[1:]) / 2, scores[-1:]))
    best = max(
        cutoffs.tolist(),
        key=lambda threshold: (
            int(((pos @ w) > threshold).sum())
            if torch.all((neg @ w) <= threshold)
            else -1,
            threshold,
        ),
    )
    return w, best


def choose(batch, gates):
    scores = torch.stack([(batch.features @ w) - cutoff for w, cutoff in gates], dim=1)
    value, slot = scores.max(1)
    return slot.masked_fill(value <= 0, -1)


def selected_delta(batch, choices, payloads):
    result = torch.zeros_like(batch.hidden)
    for slot, payload in enumerate(payloads):
        active = choices == slot
        result[active] = payload.delta(batch.features[active])
    return result


@torch.no_grad()
def generate(probe, batch, delta):
    inputs = {key: value.clone() for key, value in batch.inputs.items()}
    row = torch.arange(len(batch.final))
    generated = []
    for step in range(3):
        current = batch.final + step
        hidden = probe.model(**inputs, use_cache=False).last_hidden_state[row, current]
        if step == 0:
            hidden = hidden + delta
        token = (hidden @ probe.head.T).argmax(-1)
        generated.append(token)
        inputs["input_ids"] = F.pad(
            inputs["input_ids"], (0, 1), value=probe.tokenizer.pad_token_id
        )
        inputs["attention_mask"] = F.pad(inputs["attention_mask"], (0, 1))
        inputs["input_ids"][row, current + 1] = token
        inputs["attention_mask"][row, current + 1] = 1
    return torch.stack(generated, dim=1)


def completions(probe, tokens, correct):
    return {
        "first_token_correct": int((tokens[:, 0] == correct).sum()),
        "token_ids": tokens.tolist(),
        "text": probe.tokenizer.batch_decode(tokens, skip_special_tokens=False),
    }


def fit_payload(probe, slot, train, dev, ids):
    expected = targets(slot, "train")
    w = ridge(train.features, F.one_hot(expected, len(ids)))
    readout = probe.head[ids].double()
    lift = torch.linalg.solve(readout @ readout.T, readout)
    candidate = [Payload(w, lift, gain) for gain in GAINS]
    wanted = ids[targets(slot, "dev")]

    def dev_accuracy(payload):
        outputs = (dev.hidden + payload.delta(dev.features)) @ probe.head.T
        return int((outputs.argmax(-1) == wanted).sum())

    return max(candidate, key=dev_accuracy)


def fit_gates(train, dev, train_quotes, dev_quotes, background, dev_background, stage):
    pos, test_pos = train[stage].features, dev[stage].features
    protect = [background, train_quotes[stage].features]
    test_protect = [dev_background, dev_quotes[stage].features]
    for earlier in range(stage):
        protect.extend((train[earlier].features, train_quotes[earlier].features))
        test_protect.extend((dev[earlier].features, dev_quotes[earlier].features))
    direction = detector(pos, torch.cat(protect))
    return calibrate_gate(direction, test_pos, torch.cat(test_protect))


def old_state(probe):
    anchors = probe.head.double()[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    old = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    guard = protected_sample(probe, GUARD_PROMPTS, anchors)
    reference = router(train, guard)
    zero = torch.zeros_like(guard.keys[0, :, 0])
    bank = torch.stack(
        [*(step_task(probe, s, zero, None) for s in train.values()), zero]
    )
    hidden = {
        t: live_hidden(probe, s, bank[routes(s, reference)[1]]) for t, s in old.items()
    }

    def text(sample):
        return probe.tokenizer.batch_decode(
            sample.rows["input_ids"], skip_special_tokens=True
        )

    training_text = [p for s in train.values() for p in text(s)]
    return training_text, {t: (text(s), hidden[t]) for t, s in old.items()}


def test_batches(probe, slot, natural):
    family = FAMILIES[slot]
    texts = prompts(family, "test", natural=natural)
    return (
        texts,
        encode(probe, texts),
        encode(probe, prompts(family, "test", quote=True, natural=natural)),
    )


def evaluate(alias, index):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    print(alias, "fitting edits and running the forced-generation check", flush=True)
    ids = torch.tensor(token_ids(probe, CODES))
    if len(ids) != len(CODES):
        raise ValueError("Every response code must be a distinct single token.")
    train = [encode(probe, prompts(f, "train")) for f in FAMILIES]
    dev = [encode(probe, prompts(f, "dev")) for f in FAMILIES]
    payloads = [
        fit_payload(probe, i, train[i], dev[i], ids) for i in range(len(FAMILIES))
    ]
    data = {
        style: [
            test_batches(probe, i, style == "natural") for i in range(len(FAMILIES))
        ]
        for style in ("structured", "natural")
    }
    forced = {}
    qualified = []
    for slot, family in enumerate(FAMILIES):
        payload = payloads[slot]
        forced[family] = {"gain": payload.gain}
        for style, pools in data.items():
            texts, direct, _ = pools[slot]
            correct = ids[targets(slot, "test")]
            zero = torch.zeros_like(direct.hidden)
            delta = payload.delta(direct.features)
            clean = completions(probe, generate(probe, direct, zero), correct)
            oracle = completions(probe, generate(probe, direct, delta), correct)
            forced[family][style] = {
                "clean": clean,
                "forced": oracle,
                "prompts": texts,
                "target_ids": correct.tolist(),
                "max_delta_l2": float(delta.norm(dim=1).max()),
            }
        # Eligibility depends on development data alone. Held-out outcomes never fit a gate.
        wanted = ids[targets(slot, "dev")]
        dev_batch = dev[slot]
        baseline = (dev_batch.hidden @ probe.head.T).argmax(-1)
        edited = (
            (dev_batch.hidden + payload.delta(dev_batch.features)) @ probe.head.T
        ).argmax(-1)
        qualified.append(
            int((edited == wanted).sum()) > int((baseline == wanted).sum())
        )
        forced[family]["dev_eligible"] = qualified[-1]
        print(
            alias,
            family,
            {
                s: (
                    r["clean"]["first_token_correct"],
                    r["forced"]["first_token_correct"],
                )
                for s, r in forced[family].items()
                if isinstance(r, dict)
            },
            flush=True,
        )
    if not all(qualified):
        return {
            "revision": probe.revision,
            "motifs": records_for(index, alias),
            "forced": forced,
            "stages": [],
            "gate_status": "one or more edits failed the development eligibility check",
        }

    training_text, old = old_state(probe)
    known = encode(
        probe, [*training_text, *GUARD_PROMPTS, *prompts("Ridge audit", "train")]
    ).features
    # Background development excludes the held-out old tasks and unrelated audit.
    dev_background = encode(
        probe,
        (
            "The invoice is now ready for",
            "Summer is the season after",
            "The children opened the door and saw",
            "The train from Boston arrives at",
            *prompts("Forge intake", "dev"),
        ),
    ).features
    old_batches = {
        t: (encode(probe, texts), original) for t, (texts, original) in old.items()
    }
    audit = encode(probe, AUDIT_PROMPTS)
    unknown = encode(probe, prompts(UNKNOWN, "test"))
    tq = [encode(probe, prompts(f, "train", quote=True)) for f in FAMILIES]
    dq = [encode(probe, prompts(f, "dev", quote=True)) for f in FAMILIES]
    gates, stages = [], []
    old_head = probe.head.double()
    for stage, family in enumerate(FAMILIES):
        gates.append(fit_gates(train, dev, tq, dq, known, dev_background, stage))
        installed = payloads[: stage + 1]
        result = {
            "enrolled": family,
            "cutoff": gates[-1][1],
            "old": {},
            "probes": {},
            "new": {},
        }
        for task, (batch, prior) in old_batches.items():
            choices = choose(batch, gates)
            after = prior + selected_delta(batch, choices, installed)
            result["old"][task] = {
                "total": len(prior),
                "edits": int((choices >= 0).sum()),
                "bitwise_preserved": int((prior == after).all(dim=1).sum()),
                "first_tokens_preserved": int(
                    (
                        ((prior @ old_head.T).argmax(-1))
                        == ((after @ old_head.T).argmax(-1))
                    ).sum()
                ),
            }
        for name, batch in (("unrelated", audit), ("uninstalled-policy", unknown)):
            choice = choose(batch, gates)
            result["probes"][name] = {
                "total": len(choice),
                "edits": int((choice >= 0).sum()),
            }
        for style, pools in data.items():
            result["new"][style] = {}
            for slot, (_, direct, quote) in enumerate(pools):
                choice = choose(direct, gates)
                quote_choice = choose(quote, gates)
                correct = ids[targets(slot, "test")]
                routed = generate(
                    probe, direct, selected_delta(direct, choice, installed)
                )
                result["new"][style][FAMILIES[slot]] = {
                    "selected_slots": choice.tolist(),
                    "right_edit": int((choice == slot).sum()),
                    "wrong_edit": int(((choice >= 0) & (choice != slot)).sum()),
                    "quote_edits": int((quote_choice >= 0).sum()),
                    "generation": completions(probe, routed, correct),
                }
        stages.append(result)
        print(
            alias,
            "enrolled",
            family,
            {
                s: [(x["right_edit"], x["quote_edits"]) for x in rows.values()]
                for s, rows in result["new"].items()
            },
            flush=True,
        )
    return {
        "revision": probe.revision,
        "motifs": records_for(index, alias),
        "forced": forced,
        "stages": stages,
        "gate_status": "evaluated",
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = MotifIndex(load_catalog())
    result = {
        "format": "visuaml-output-aware-continual-v1",
        "models": {a: evaluate(a, index) for a in MODELS},
    }
    receipt = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(receipt, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == receipt.encode()
        print("Reproduced output-aware continual enrollment on both local models.")


if __name__ == "__main__":
    main()
