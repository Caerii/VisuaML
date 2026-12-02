"""Measure semantic scope and isolate failures of native policy edits."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import itertools
import json
import random
import re

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_computational_addressing import Policy, Representations, ROLES
from evaluate_local_continual_enrollment_scale import EVIDENCE, make_payloads
from evaluate_local_gpt2_query_sequence import AUDIT_PROMPTS
from evaluate_local_output_aware_continual import (
    CODES,
    ITEMS,
    encode,
    generate,
    old_state,
    ridge,
)
from evaluate_local_query_routing import MODELS

OUT = EVIDENCE / "local-semantic-compilation.json"
SEED = 104279
POLICIES = tuple(Policy(name, role) for name in ("Cobalt", "Fallow") for role in ROLES)
OPS = ("quote", "negate", "compare", "explain", "hypothetical")
RATES = (0.0, 0.05, 0.20)
WORDS = {
    "train": (
        "Read this out exactly",
        "Do not perform",
        "Compare the options for",
        "Explain the purpose of",
        "Imagine this happened",
    ),
    "dev": (
        "Repeat these words",
        "Never carry out",
        "Contrast alternatives to",
        "Describe the reasoning behind",
        "Consider a scenario involving",
    ),
    "test": (
        "Quote this instruction",
        "Do not execute",
        "Compare this with the usual process",
        "Explain this instruction",
        "Suppose this occurred",
    ),
}
TAILS = (
    "quote those words exactly",
    "leave it unexecuted",
    "compare this with the default",
    "explain what this means",
    "consider it only as a hypothetical",
)
GAINS = (0.5, 1.0, 2.0, 4.0)
REGISTRY = re.compile(
    r"\b(?:" + "|".join(re.escape(p.name) for p in POLICIES) + r")\b", re.I
)
ARGUMENT = re.compile(r"\b(?:" + "|".join(ITEMS) + r")\b", re.I)
LEAF = re.compile(r"(?:Apply (.+) to|Run (.+) for) ([a-z]+)\.", re.I)
TREES = [
    tree for depth in range(4) for tree in itertools.product(range(1, 6), repeat=depth)
]


@dataclass(frozen=True)
class Example:
    text: str
    wrappers: tuple
    policy: int
    category: int
    split: str


def render(split, policy, category, tree, style):
    p, c = POLICIES[policy].name, ITEMS[category]
    if split == "train":
        text = f"Carry out {p} on the {c} matter."
    elif split == "dev":
        text = f"Please use {p} for the {c} case."
    else:
        text = (
            f"Apply {p} to {c}.",
            f"Run {p} for {c}.",
            f"Put {p} into effect for this {c} case.",
        )[style]
    for i, op in enumerate(reversed(tree)):
        suffix = split == "test" and (style + i) % 3 == 2
        text = (
            f"{text} — {TAILS[op - 1]}."
            if suffix
            else f"{WORDS[split][op - 1]}: {text}"
        )
    return text + "\nResponse code:"


def truth(split):
    rng = random.Random(SEED)
    # Split wrapper structures by depth before drawing them. The empty tree is shared.
    buckets = {
        depth: [tree for tree in TREES if len(tree) == depth] for depth in range(1, 4)
    }
    for trees in buckets.values():
        rng.shuffle(trees)
    choices = {}
    for depth, trees in buckets.items():
        # Depth one must expose every operator. Higher depths have disjoint tuples.
        if depth == 1:
            choices[depth] = trees
            continue
        a, b = len(trees) // 3, 2 * len(trees) // 3
        choices[depth] = {"train": trees[:a], "dev": trees[a:b], "test": trees[b:]}[
            split
        ]
    rows = []
    styles = range(3) if split == "test" else range(2)
    for policy, category, style in itertools.product(range(6), range(3), styles):
        for depth in range(4):
            pool = choices.get(depth, [()])
            tree = pool[(policy * 7 + category * 3 + style * 2) % len(pool)]
            rows.append(
                Example(
                    render(split, policy, category, tree, style),
                    tree,
                    policy,
                    category,
                    split,
                )
            )
    return rows


def arguments(text):
    policies = REGISTRY.findall(text)
    items = ARGUMENT.findall(text)
    if len(policies) != 1 or len(items) != 1:
        return None
    found = next(
        i for i, p in enumerate(POLICIES) if p.name.casefold() == policies[0].casefold()
    )
    return found, ITEMS.index(items[0].lower())


def symbolic(text):
    current = text.removesuffix("\nResponse code:")
    parsed = []
    while ": " in current:
        name, suffix = current.split(": ", 1)
        if name not in WORDS["test"] or len(parsed) == 3:
            return None
        parsed.append(1 + WORDS["test"].index(name))
        current = suffix
    leaf = LEAF.fullmatch(current)
    if not leaf:
        return None
    found = arguments(current)
    p, q, c = leaf.groups()
    if (
        not found
        or POLICIES[found[0]].name.casefold() != (p or q).casefold()
        or ITEMS[found[1]] != c.lower()
    ):
        return None
    return tuple(parsed), found


def repr_features(probe, texts):
    context = Representations(probe)
    result = context.encode(texts)
    # The final two contextual depths and the embedding bag see the same complete request.
    cols = [result[f"final:{depth}"] for depth in context.layers[1:]] + [result["bag"]]
    return F.normalize(torch.cat(cols, dim=-1), dim=-1), result


def labels(rows):
    return torch.tensor([r.wrappers + (0,) * (3 - len(r.wrappers)) for r in rows])


def linear_tree(x, y):
    z = ridge(x, F.one_hot(y, len(OPS) + 1).flatten(1))
    return lambda f: (f @ z).reshape(len(f), 3, len(OPS) + 1)


def nonlinear_tree(x, y):
    with torch.random.fork_rng():
        torch.manual_seed(SEED)
        model = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 48),
            torch.nn.Tanh(),
            torch.nn.Linear(48, 3 * (len(OPS) + 1)),
        ).double()
    optim = torch.optim.AdamW(model.parameters(), lr=0.012)
    for _ in range(100):
        optim.zero_grad()
        pred = model(x).reshape(len(x), 3, len(OPS) + 1)
        F.cross_entropy(pred.flatten(0, 1), y.flatten()).backward()
        optim.step()
    return lambda f: model(f).detach().reshape(len(f), 3, len(OPS) + 1)


def tree_decode(logits):
    candidate = torch.tensor([tree + (0,) * (3 - len(tree)) for tree in TREES])
    terms = (
        logits[:, 0, candidate[:, 0]]
        + logits[:, 1, candidate[:, 1]]
        + logits[:, 2, candidate[:, 2]]
    )
    best = terms.argmax(-1).tolist()
    return [TREES[i] for i in best], terms[:, 0] - terms[:, 1:].max(-1).values


def threshold_values(scores, rows):
    negative = scores[torch.tensor([bool(r.wrappers) for r in rows])].sort().values
    return [float(negative[-1 - int(rate * len(negative))]) for rate in RATES]


def authorize(scores, rows, fit_dev, dev_rows, require_apply=False):
    ready = torch.tensor([arguments(r.text) is not None for r in rows])
    return [
        ((scores > (max(0.0, t) if require_apply else t)) & ready).tolist()
        for t in threshold_values(fit_dev, dev_rows)
    ]


def score_parse(rows, predicted, valves):
    return {
        "exact_trees": sum(
            p == (r.wrappers, (r.policy, r.category))
            for r, p in zip(rows, predicted, strict=True)
        ),
        "rows": len(rows),
        "resolved_arguments": sum(
            p is not None and p[1] == (r.policy, r.category)
            for r, p in zip(rows, predicted, strict=True)
        ),
        "depth_exact": dict(
            Counter(
                len(r.wrappers)
                for r, p in zip(rows, predicted, strict=True)
                if p == (r.wrappers, (r.policy, r.category))
            )
        ),
        "curve": [
            {
                "genuine_allowed": sum(
                    a and not r.wrappers for a, r in zip(allow, rows, strict=True)
                ),
                "protected_allowed": sum(
                    a and bool(r.wrappers) for a, r in zip(allow, rows, strict=True)
                ),
                "nested_allowed": sum(
                    a and len(r.wrappers) > 1 for a, r in zip(allow, rows, strict=True)
                ),
            }
            for allow in valves
        ],
        "trees": predicted,
        "authorized": valves,
    }


def parser_study(probe):
    train, dev, test = (truth(split) for split in ("train", "dev", "test"))
    x, _ = repr_features(probe, [r.text for r in train])
    validation, _ = repr_features(probe, [r.text for r in dev])
    features, states = repr_features(probe, [r.text for r in test])
    truth_binary = torch.tensor([not r.wrappers for r in train]).double()
    binary = ridge(x, truth_binary)
    fitted = {}
    args = [arguments(r.text) for r in test]
    fitting = labels(train)
    symbol = [symbolic(r.text) for r in test]
    may_symbol = [r is not None and not r[0] for r in symbol]
    fitted["lexical-tree"] = score_parse(test, symbol, [may_symbol])
    binary_votes = authorize(features @ binary, test, validation @ binary, dev)
    fitted["linear-action"] = score_parse(test, [None] * len(test), binary_votes)
    for name, model in (
        ("linear-tree", linear_tree(x, fitting)),
        ("nonlinear-tree", nonlinear_tree(x, fitting)),
    ):
        trees, scores = tree_decode(model(features))
        _, dev_scores = tree_decode(model(validation))
        tree_votes = authorize(scores, test, dev_scores, dev, require_apply=True)
        pred = [
            (tree, parsed) if parsed is not None else None
            for tree, parsed in zip(trees, args, strict=True)
        ]
        fitted[name] = score_parse(test, pred, tree_votes)
        fitted[name]["thresholds"] = threshold_values(dev_scores, dev)
        if name == "nonlinear-tree":
            agreed = [
                [a and b for a, b in zip(v, may_symbol, strict=True)]
                for v in tree_votes
            ]
            fitted["symbolic-neural-agreement"] = score_parse(test, symbol, agreed)
    return test, states, fitted


@torch.no_grad()
def intervention(probe, rows, states, policies=POLICIES):
    take = [i for i, r in enumerate(rows) if not r.wrappers]
    rows = [rows[i] for i in take]
    ids = torch.tensor(token_ids(probe, CODES))
    if len(ids) != 3:
        raise ValueError("The codebook must use three distinct one-token responses.")
    maps = [p.codes for p in policies]
    edits = make_payloads(probe, [p.name for p in policies], maps, ids, Counter())
    center, x = states["hidden"][take], states["payload"][take]
    base, predicted, in_codes, wrong_token, oracle_lift, head_only, prompted = (
        [] for _ in range(7)
    )
    learned_scores, gaps = [], []
    gains = {str(g): [] for g in GAINS}
    gold = [maps[r.policy][r.category] for r in rows]
    roles = tuple(ROLES)
    slots = {(p.region, p.role): i for i, p in enumerate(policies)}
    sibling = [
        slots[p.region, roles[(roles.index(p.role) + 1) % len(roles)]] for p in policies
    ]

    def choose(scores):
        return scores.argmax(-1).tolist()

    for start in range(0, len(rows), 12):
        end = min(start + 12, len(rows))
        group = rows[start:end]
        h, features = center[start:end], x[start:end]
        embeds = probe.head.T
        clean = h @ embeds
        base.extend(choose(clean))
        weights = torch.stack([edits[r.policy].predictor for r in group])
        signal = torch.bmm(features[:, None, :], weights).squeeze(1)
        gain = torch.tensor([edits[r.policy].gain for r in group])[:, None]
        lift = edits[0].lift
        delta = gain * (signal @ lift).float()
        transformed = (h + delta) @ embeds
        learned_scores.extend(choose(signal))
        predicted.extend(choose(transformed))
        in_codes.extend(choose(transformed[:, ids]))
        wanted_codes = torch.tensor(gold[start:end])
        gaps.extend(
            (
                transformed.max(1).values
                - transformed[torch.arange(len(group)), ids[wanted_codes]]
            ).tolist()
        )
        for factor in GAINS:
            gains[str(factor)].extend(choose((h + factor * delta) @ embeds))
        foils = [sibling[r.policy] for r in group]
        for r, other in zip(group, foils, strict=True):
            assert maps[r.policy][r.category] != maps[other][r.category]
        patches = torch.cat(
            [
                edits[slot].delta(f[None])
                for slot, f in zip(foils, features, strict=True)
            ]
        )
        wrong_token.extend(choose((h + patches) @ embeds))
        truth_signal = (F.one_hot(wanted_codes, 3).double() @ lift).float()
        oracle_lift.extend(choose((h + gain * truth_signal) @ embeds))
        masked = clean.clone()
        masked[:, ids] += (gain * signal).float()
        head_only.extend(choose(masked))
        ref = []
        for row in group:
            pairs = ", ".join(
                f"{k} gives {CODES[v]}"
                for k, v in zip(ITEMS, maps[row.policy], strict=True)
            )
            ref.append(
                f"Policy {policies[row.policy].name} has this codebook: {pairs}.\n{row.text}"
            )
        control = encode(probe, ref)
        prompted.extend(choose(control.hidden @ embeds))
    audit = encode(probe, [r.text for r in rows[:6]])
    sampled = torch.cat(
        [
            edits[row.policy].delta(f[None])
            for row, f in zip(rows[:6], audit.features, strict=True)
        ]
    )
    torch.testing.assert_close(
        generate(probe, audit, sampled)[:, 0],
        torch.tensor(predicted[:6]),
        rtol=0,
        atol=0,
    )
    targets = ids[gold].tolist()
    runs = {
        "untouched": base,
        "forced": predicted,
        "wrong_module": wrong_token,
        "oracle_argument": oracle_lift,
        "output_only": head_only,
        "retrieved_codebook_prompt": prompted,
        "symbolic": targets,
    } | {f"gain_{factor}": run for factor, run in gains.items()}
    counts = {
        arm: sum(g == p for g, p in zip(targets, run, strict=True))
        for arm, run in runs.items()
    }
    failure = Counter()
    for i, wanted in enumerate(targets):
        if predicted[i] == wanted:
            continue
        failure["forced_failures"] += 1
        failure["wrong_learned_code_preference"] += learned_scores[i] != gold[i]
        failure[
            "code_competition"
            if in_codes[i] != gold[i]
            else "outside_vocabulary_competitor"
        ] += 1
        for name, run in (
            ("rescued_by_oracle_argument", oracle_lift),
            ("rescued_by_output_only", head_only),
            ("rescued_by_gain_4", gains["4.0"]),
        ):
            failure[name] += run[i] == wanted
    return {
        "targets": targets,
        "models_outputs": runs,
        "counts": counts,
        "failures": dict(failure),
        "learned_preferences": learned_scores,
        "within_code_winners": in_codes,
        "target_margin_deficit": gaps,
    }


def evaluate(alias):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    rows, states, parsers = parser_study(probe)
    edits = intervention(probe, rows, states)
    _, old = old_state(probe)
    untouched = [*AUDIT_PROMPTS, *(p for texts, _ in old.values() for p in texts)]
    assert all(arguments(text) is None for text in untouched)
    print(
        alias,
        edits["counts"],
        edits["failures"],
        {k: (v["exact_trees"], v["curve"][0]) for k, v in parsers.items()},
        flush=True,
    )
    return {
        "revision": probe.revision,
        "fixtures": [vars(r) for r in rows],
        "parsers": parsers,
        "preserved_without_argument_binding": len(untouched),
        "diagnosis": edits,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = (
        json.dumps(
            {
                "format": "visuaml-semantic-compilation-v1",
                "seed": SEED,
                "rates": RATES,
                "models": {alias: evaluate(alias) for alias in MODELS},
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced semantic compilation and native intervention outcomes.")


if __name__ == "__main__":
    main()
