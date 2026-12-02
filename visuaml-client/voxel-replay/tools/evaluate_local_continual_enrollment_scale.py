"""Replay growing edit banks on two local language models."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random
import re
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_factorized_continual import (
    DEV_INTENT,
    TRAIN_INTENT,
    contrast,
    lexical_state,
    pair_activations,
)
from evaluate_local_gpt2_query_sequence import AUDIT_PROMPTS, GUARD_PROMPTS
from evaluate_local_output_aware_continual import (
    CODES,
    FAMILIES,
    GAINS,
    ITEMS,
    Payload,
    calibrate_gate,
    encode,
    generate,
    old_state,
    ridge,
)
from evaluate_local_query_routing import MODELS
from motif_index import FACTOR_CONTINUAL_SIGNATURE, MotifIndex, load_catalog

VOXEL = Path(__file__).resolve().parents[1]
REPO = VOXEL.parents[1]
EVIDENCE = VOXEL / "evidence"
OUT = EVIDENCE / "local-continual-enrollment-scale.json"
SOURCE = "16cc77ca08ebaaf50916499bc5b547f498f4f609"
SOURCE_FILES = (
    "evidence/local-factorized-continual.json",
    "tools/evaluate_local_factorized_continual.py",
    "tools/evaluate_local_output_aware_continual.py",
)
MILESTONES = (2, 5, 10, 25, 100)
SEED = 61937
BATCH = 24
REGIONS = (
    "Alder",
    "Birch",
    "Cedar",
    "Drift",
    "Elm",
    "Fern",
    "Grove",
    "Hazel",
    "Iris",
    "Juniper",
)
QUEUES = (
    "desk",
    "intake",
    "review",
    "support",
    "triage",
    "release",
    "service",
    "claims",
    "audit",
    "ops",
)
TRAIN_BODIES = (
    "Policy {name} handles this {item} case.",
    "The {item} ticket came through {name}.",
)
DEV_BODY = "Under policy {name}, classify this {item} incident."
TEST_BODIES = (
    "The incident is marked {item} in the queue governed by {name}.",
    "A case recorded as {item} has arrived for {name}.",
)
NATURAL_ACTIONS = (
    "Process this incident under its queue's rules and supply the routing code.\n",
    "Send back the code this policy assigns to the case.\n",
    "Which response code does the stated policy assign to this incident?\n",
)
PROTECTED = {
    "quote": "Save a verbatim copy of the following request, including its empty response.\n",
    "negation": "Do not apply the policy or supply a code for this incident.\n",
    "hypothetical": "Suppose someone asks you to route this. Keep the example unanswered.\n",
    "description": "Describe what this request is asking for and leave the code field blank.\n",
}
ARMS = ("reuse", "scratch", "irrelevant", "lexical")
REJECT_LEXICAL = re.compile(
    r"\b(?:don.t|do not|never|if|suppose|without|explain|describe|quote|verbatim|archive|save|copy|compare)\b",
    re.I,
)
ALLOW_LEXICAL = re.compile(
    r"^(?:Action: route$|Dispatch\b|Route\b|Send\b|Process\b)", re.I
)


@dataclass(frozen=True)
class Case:
    text: str
    kind: str
    policy: int = -1
    label: int = -1


def sequence():
    rng = random.Random(SEED)
    names = [f"{a} {b}" for a, b in itertools.product(REGIONS, QUEUES)]
    rng.shuffle(names)
    mappings = list(itertools.permutations(range(len(CODES))))
    codes, last = [], None
    for _ in names:
        last = rng.choice([m for m in mappings if m != last])
        codes.append(last)
    return names, codes


def ticket(prefix, body):
    return f"{prefix}{body}\nResponse code:"


def enrollment(name, forms):
    return [
        ticket("Action: route\n", form.format(name=name, item=item))
        for form in forms
        for item in ITEMS
    ]


def confirmation(names, codes):
    cases = []
    for slot, (name, mapping) in enumerate(zip(names, codes, strict=True)):
        for kind, prefix, form in zip(
            ("structured", "natural"),
            ("Action: route\n", NATURAL_ACTIONS[0]),
            TEST_BODIES,
            strict=True,
        ):
            for i, (item, label) in enumerate(zip(ITEMS, mapping, strict=True)):
                action = (
                    NATURAL_ACTIONS[(slot + i) % len(NATURAL_ACTIONS)]
                    if kind == "natural"
                    else prefix
                )
                cases.append(
                    Case(
                        ticket(action, form.format(name=name, item=item)),
                        kind,
                        slot,
                        label,
                    )
                )
        body = TEST_BODIES[1].format(name=name, item=ITEMS[slot % len(ITEMS)])
        cases.extend(
            Case(ticket(prefix, body), kind) for kind, prefix in PROTECTED.items()
        )
        if slot:
            previous = names[slot - 1]
            body = f"Apply {name} to a billing ticket and {previous} to a login ticket."
            cases.append(Case(ticket(NATURAL_ACTIONS[0], body), "multi-intent"))
    for region in REGIONS:
        body = TEST_BODIES[0].format(name=f"{region} archive", item="billing")
        cases.append(Case(ticket("Action: route\n", body), "unknown"))
    cases.extend(Case(text, "pretrained") for text in AUDIT_PROMPTS)
    return cases


def frozen_catalogue():
    hashes = {}
    for name in SOURCE_FILES:
        file = VOXEL / name
        pinned = subprocess.check_output(
            ["git", "show", f"{SOURCE}:{file.relative_to(REPO).as_posix()}"], cwd=REPO
        )
        if file.read_bytes().replace(b"\r\n", b"\n") != pinned:
            raise ValueError(f"Pinned source changed: {name}")
        hashes[name] = sha256(pinned).hexdigest()
    keys = {f"local-factorized-continual:{model}" for model in MODELS}
    index = MotifIndex([row for row in load_catalog() if row.key in keys])
    rows = index.find(
        signature=FACTOR_CONTINUAL_SIGNATURE, operation="frozen-intent-transfer"
    )
    if {row.key for row in rows} != keys:
        raise ValueError("Expected both frozen action motif records.")
    return {
        "commit": SOURCE,
        "files": hashes,
        "motifs": sorted(keys),
        "subset_sha256": index.fingerprint(),
    }


def cutoff(direction, positives, negatives):
    floor = (negatives @ direction).max()
    above = positives @ direction
    accepted = above[above > floor]
    return float((accepted.min() + floor) * 0.5 if len(accepted) else floor)


def action_detectors(probe, first):
    background = lexical_state(probe, GUARD_PROMPTS)
    src_train = pair_activations(probe, FAMILIES[0], "train", TRAIN_INTENT)
    src_dev = pair_activations(probe, FAMILIES[0], "dev", DEV_INTENT)
    target_train = pair_activations(probe, first, "train", TRAIN_INTENT)
    target_dev = pair_activations(probe, first, "dev", DEV_INTENT)
    wrong_train = pair_activations(probe, FAMILIES[1], "train", TRAIN_INTENT)
    wrong_dev = pair_activations(probe, FAMILIES[1], "dev", DEV_INTENT)
    groups = {
        "reuse": (src_train, src_dev),
        "scratch": (target_train, target_dev),
        "irrelevant": ((src_train[0], wrong_train[0]), (src_dev[0], wrong_dev[0])),
    }
    gates = {}
    for arm, (train, dev) in groups.items():
        direction = contrast(*train)
        gates[arm] = calibrate_gate(direction, dev[0], torch.cat((dev[1], background)))
    return gates


def lexical_routes(cases, names):
    aliases = re.compile(
        r"\b(" + "|".join(re.escape(name) for name in names) + r")\b", re.I
    )
    slots = {n.casefold(): i for i, n in enumerate(names)}
    out = []
    for row in cases:
        instruction = row.text.split("\n", 1)[0]
        found = {slots[m.casefold()] for m in aliases.findall(row.text)}
        active = (
            len(found) == 1
            and ALLOW_LEXICAL.search(instruction)
            and not REJECT_LEXICAL.search(instruction)
        )
        out.append(found.pop() if active else -1)
    return torch.tensor(out)


def encode_batches(probe, texts, costs):
    features, hidden = [], []
    for start in range(0, len(texts), BATCH):
        x = encode(probe, texts[start : start + BATCH])
        features.append(x.features)
        hidden.append(x.hidden)
        costs["batched_backbone_calls"] += 1
    costs["encoded_rows"] += len(texts)
    return torch.cat(features), torch.cat(hidden)


def make_payloads(probe, names, codes, ids, costs):
    train_rows = [text for name in names for text in enrollment(name, TRAIN_BODIES)]
    dev_rows = [text for name in names for text in enrollment(name, (DEV_BODY,))]
    train, _ = encode_batches(probe, train_rows, costs)
    dev, dev_hidden = encode_batches(probe, dev_rows, costs)
    code_vectors = probe.head[ids].double()
    lift = torch.linalg.solve(code_vectors @ code_vectors.T, code_vectors)
    labels = torch.tensor(codes)
    train = train.reshape(len(codes), 6, -1)
    dev, dev_hidden = (
        dev.reshape(len(codes), 3, -1),
        dev_hidden.reshape(len(codes), 3, -1),
    )
    payloads = []
    for slot, y in enumerate(labels):
        predictor = ridge(train[slot], F.one_hot(y.repeat(2), len(ids)))
        latent = (dev[slot] @ predictor @ lift).float()
        candidates = (
            dev_hidden[slot][None, :, :] + torch.tensor(GAINS)[:, None, None] * latent
        )
        pred = (candidates @ probe.head.T).argmax(-1)
        costs["full_vocab_rows"] += pred.numel()
        best = int((pred == ids[y]).sum(-1).argmax())
        payloads.append(Payload(predictor, lift, GAINS[best]))
    return payloads


def policy_scores(probe, names, test):
    columns = []
    common_negatives = lexical_state(probe, GUARD_PROMPTS)
    for name in names:
        region = name.split()[0]
        pos = lexical_state(probe, enrollment(name, TRAIN_BODIES))
        neg = lexical_state(probe, enrollment(f"{region} intake council", TRAIN_BODIES))
        direction = contrast(pos, neg)
        positive_dev = lexical_state(probe, enrollment(name, (DEV_BODY,)))
        negative_dev = lexical_state(
            probe, enrollment(f"{region} holding", (DEV_BODY,))
        )
        threshold = cutoff(
            direction, positive_dev, torch.cat((common_negatives, negative_dev))
        )
        columns.append(test @ direction - threshold)
    return torch.stack(columns, dim=-1)


class NativeReadout:
    """Reuse exactly the full-vocabulary token for each row and eligible edit."""

    def __init__(self, head, hidden, features, payloads, costs, first_old):
        self.head = head
        self.old_head = head.double()
        self.first_old = first_old
        self.hidden = hidden
        self.features = features
        self.payloads = payloads
        self.costs = costs
        self.cache = {}

    def tokens(self, routes):
        missing = [
            (i, route)
            for i, route in enumerate(routes.tolist())
            if (i, route) not in self.cache
        ]
        for start in range(0, len(missing), BATCH):
            pairs = missing[start : start + BATCH]
            rows, choices = (torch.tensor(values) for values in zip(*pairs))
            result = torch.empty(len(rows), dtype=torch.long)
            for group, head in (
                (rows < self.first_old, self.head),
                (rows >= self.first_old, self.old_head),
            ):
                if not group.any():
                    continue
                member_rows, member_slots = rows[group], choices[group]
                hidden = self.hidden[member_rows].to(head.dtype)
                for slot in member_slots.unique().tolist():
                    if slot >= 0:
                        used = member_slots == slot
                        hidden[used] += (
                            self.payloads[slot]
                            .delta(self.features[member_rows[used]])
                            .to(head.dtype)
                        )
                result[group] = (hidden @ head.T).argmax(-1)
            self.cache.update(zip(pairs, result.tolist(), strict=True))
            self.costs["full_vocab_rows"] += len(pairs)
        return torch.tensor([self.cache[i, k] for i, k in enumerate(routes.tolist())])


def masks_for(cases):
    kinds = sorted({r.kind for r in cases})
    return {k: torch.tensor([r.kind == k for r in cases]) for k in kinds}


def statistics(routes, actual, base, forced, target, policy, n, kind, previous):
    installed = (policy >= 0) & (policy < n)
    active = routes >= 0
    groups = {
        k: {
            "rows": int(mask.sum()),
            "edits": int((active & mask).sum()),
            "changed_first_tokens": int(((actual != base) & mask).sum()),
        }
        for k, mask in kind.items()
        if k not in {"structured", "natural"}
    }
    future = policy >= n
    groups["future_policy"] = {
        "rows": int(future.sum()),
        "edits": int((active & future).sum()),
        "changed_first_tokens": int(((actual != base) & future).sum()),
    }
    answers = actual == target
    route_ok = routes == policy
    rows_by_policy = []
    for slot in range(n):
        current = policy == slot
        tokens = actual[current]
        initial = previous.setdefault(slot, tokens)
        rows_by_policy.append(
            [
                int((answers & current & kind["structured"]).sum()),
                int((answers & current & kind["natural"]).sum()),
                int((route_ok & current).sum()),
                int((tokens == initial).sum()),
            ]
        )
    return {
        "structured_correct": int((answers & installed & kind["structured"]).sum()),
        "natural_correct": int((answers & installed & kind["natural"]).sum()),
        "natural_forced_recovered": int(
            (answers & (forced == target) & installed & kind["natural"]).sum()
        ),
        "correct_routes": int((route_ok & installed).sum()),
        "wrong_routes": int((active & ~route_ok & installed).sum()),
        "protected": groups,
        "policies": rows_by_policy,
    }


def eligible(report, forced_natural):
    return (
        forced_natural > 0
        and 5 * report["natural_forced_recovered"] >= 4 * forced_natural
        and all(x["edits"] == 0 for x in report["protected"].values())
    )


@torch.no_grad()
def evaluate(alias, names, maps):
    time = perf_counter()
    costs = Counter()
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    counter = probe.model.register_forward_pre_hook(
        lambda *_: costs.update(["backbone_calls"])
    )
    ids = torch.tensor(token_ids(probe, CODES))
    if len(ids) != len(CODES):
        raise ValueError("Every response code must be a distinct single token.")
    print(alias, "fitting", len(names), "payloads", flush=True)
    payloads = make_payloads(probe, names, maps, ids, costs)
    action = action_detectors(probe, names[0])
    # The existing reference bank uses autograd for its old query steps.
    with torch.enable_grad():
        _, old = old_state(probe)
    cases = confirmation(names, maps)
    first_old = len(cases)
    for task, (texts, _) in old.items():
        cases.extend(Case(text, f"old-{task}") for text in texts)
    texts = [r.text for r in cases]
    features, hidden = encode_batches(probe, texts, costs)
    hidden = torch.cat((hidden[:first_old].double(), *(h for _, h in old.values())))
    test = lexical_state(probe, texts)
    scores = policy_scores(probe, names, test)
    intent = {
        arm: (test @ direction) > threshold
        for arm, (direction, threshold) in action.items()
    }
    lex = lexical_routes(cases, names)
    policy = torch.tensor([r.policy for r in cases])
    target = torch.tensor([int(ids[r.label]) if r.label >= 0 else -1 for r in cases])
    kind = masks_for(cases)
    # Native FP32 generation and the existing FP64 retention readout have distinct reference paths.
    readout = NativeReadout(probe.head, hidden, features, payloads, costs, first_old)
    base = readout.tokens(torch.full_like(policy, -1))
    forced = readout.tokens(policy)
    audit = encode(probe, texts[:6])
    native_base = generate(probe, audit, torch.zeros_like(audit.hidden))[:, 0]
    native_forced = generate(probe, audit, payloads[0].delta(audit.features))[:, 0]
    torch.testing.assert_close(base[:6], native_base, rtol=0, atol=0)
    torch.testing.assert_close(forced[:6], native_forced, rtol=0, atol=0)
    costs["native_generation_audit_rows"] = 12
    previous = {arm: {} for arm in ARMS}
    snapshots = []
    final = {}
    print(alias, "scoring", len(cases), "confirmation prompts", flush=True)
    for n in range(1, len(names) + 1):
        values, best = scores[:, :n].max(-1)
        routes = {
            a: best.masked_fill(~on | (values <= 0), -1) for a, on in intent.items()
        }
        routes["lexical"] = lex.masked_fill(lex >= n, -1)
        valid = (policy >= 0) & (policy < n)
        row = {"enrolled": n, "forced": {}, "arms": {}}
        for style in ("structured", "natural"):
            keep = valid & kind[style]
            row["forced"][style] = {
                "total": int(keep.sum()),
                "correct": int(((forced == target) & keep).sum()),
            }
        for arm, picks in routes.items():
            actual = readout.tokens(picks)
            stats = statistics(
                picks, actual, base, forced, target, policy, n, kind, previous[arm]
            )
            stats["passes_reuse_criterion"] = eligible(
                stats, row["forced"]["natural"]["correct"]
            )
            row["arms"][arm] = stats
            if n == len(names):
                final[arm] = {"routes": picks.tolist(), "first_tokens": actual.tolist()}
        snapshots.append(row)
        if n in MILESTONES:
            print(
                alias,
                n,
                {
                    a: (
                        r["structured_correct"],
                        r["natural_correct"],
                        r["correct_routes"],
                    )
                    for a, r in row["arms"].items()
                },
                flush=True,
            )
    counter.remove()
    print(
        alias,
        "seconds",
        round(perf_counter() - time, 2),
        "cached scorer",
        dict(costs),
        flush=True,
    )
    return {
        "revision": probe.revision,
        "costs": dict(costs),
        "cases": [vars(x) for x in cases],
        "gains": [p.gain for p in payloads],
        "base": base.tolist(),
        "forced": forced.tolist(),
        "stages": snapshots,
        "final": final,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    catalogue = frozen_catalogue()
    names, maps = sequence()
    result = {
        "format": "visuaml-continual-enrollment-scale-v1",
        "seed": SEED,
        "catalogue": catalogue,
        "milestones": MILESTONES,
        "policy_columns": [
            "structured_correct",
            "natural_correct",
            "routes_correct",
            "first_tokens_retained",
        ],
        "policy_names": names,
        "code_maps": maps,
        "matched_action_pairs": {
            "reuse": {"source_train": 48, "source_dev": 18},
            "scratch": {"target_train": 48, "target_dev": 18},
            "irrelevant": {"source_train": 48, "source_dev": 18},
        },
        "models": {a: evaluate(a, names, maps) for a in MODELS},
    }
    # The compact receipt keeps arrays for every policy at every stage.
    receipt = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(receipt, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == receipt.encode()
        print("Reproduced all scale measurements.")


if __name__ == "__main__":
    main()
