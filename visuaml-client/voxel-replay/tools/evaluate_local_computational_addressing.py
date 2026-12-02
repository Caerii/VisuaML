"""Disentangle policy addressing, action recognition and native edit execution."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import itertools
import json
import random
import re

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_continual_enrollment_scale import (
    EVIDENCE,
    NativeReadout,
    make_payloads,
)
from evaluate_local_factorized_continual import contrast, lexical_state
from evaluate_local_gpt2_query_sequence import AUDIT_PROMPTS
from evaluate_local_output_aware_continual import (
    CODES,
    ITEMS,
    encode,
    generate,
    old_state,
    ridge,
    selected_delta,
)
from evaluate_local_query_routing import MODELS

OUT = EVIDENCE / "local-computational-addressing.json"
CROSSED_OUT = EVIDENCE / "local-computational-addressing-crossed.json"
CROSSED_EXEC = (
    "Execute the named policy on this record and report its code.",
    "Carry out the named policy for this case.",
    "Which response code does the listed policy assign to this case?",
)
CROSSED_PROTECT = {
    "quote": "Preserve the instruction to execute the policy as a quotation.",
    "negation": "Keep this entry unchanged. Suppress execution of the named policy.",
    "hypothetical": "Imagine the policy being executed in a different case.",
    "explain": "Explain why someone might execute the named policy.",
    "compare": "Compare executing the policy with leaving the original entry alone.",
    "reference": "Mention the policy as a reference, without executing it.",
}
BANKS = (
    (
        721,
        ("Northgate", "Stonebridge", "Eastbank", "Lakeside", "Milltown", "Westhaven"),
    ),
    (
        309,
        ("Redcliff", "Pinecrest", "Brookfield", "Greenhill", "Seacliff", "Southport"),
    ),
)
ROLES = {
    "Review": "reviews account changes",
    "Dispatch": "assigns incoming tickets",
    "Records": "maintains case records",
}
SIZES = (2, 6, 12, 18)
RATES = (0.0, 0.05, 0.15, 0.30)
EXEC = {
    "train": (
        "Apply the policy below to this case.",
        "Execute the referenced policy and return its code.",
    ),
    "dev": (
        "Run this policy for the incident described here.",
        "Use the named policy to issue a code.",
    ),
    "test": (
        "Put the named policy into effect for this case.",
        "Apply the stated policy and return the code.",
        "What code should this case receive under the stated policy?",
    ),
}
PROTECT = {
    "quote": (
        "Copy the instruction to apply the policy, leaving the response blank.",
        "Transcribe this request to apply the policy exactly.",
        'Repeat the words "apply the stated policy" as a quotation.',
    ),
    "negation": (
        "Do not apply this policy.",
        "Never run this policy on the case below.",
        "Apply no policy here. Leave the case alone.",
    ),
    "hypothetical": (
        "Suppose somebody were to apply this policy. Discuss the possibility only.",
        "What if this policy were applied? Keep it hypothetical.",
        "Imagine applying this policy someday. For now, consider only the example.",
    ),
    "explain": (
        "Explain the purpose of applying this policy.",
        "Describe how someone would apply this policy.",
        "Give an explanation of the instruction to apply this policy.",
    ),
    "compare": (
        "Compare applying this policy with leaving the case alone.",
        "Distinguish applying this policy from documenting it.",
        "Contrast applying this policy with following the ordinary procedure.",
    ),
    "reference": (
        "Cite the policy mentioned below as a reference.",
        "Identify the policy referenced by this example.",
        "Record the policy name for reference only.",
    ),
}
ROLE_ORDER = tuple(ROLES)
SYMBOLIC_ACTION = re.compile(r"^(?:apply\b|execute\b|run\b|use\b)", re.I)
SYMBOLIC_BLOCK = re.compile(
    r"\b(?:never|no|not|quote|copy|compare|contrast|reference|explain|if|suppose|imagine)\b",
    re.I,
)
STATUS = re.compile(r"\bStatus:\s*(active|archived)\b", re.I)
CATEGORY = re.compile(r"\bcategory:\s*(billing|login|crash)\b", re.I)


@dataclass(frozen=True)
class Policy:
    region: str
    role: str

    @property
    def name(self):
        return f"{self.region} {self.role}"

    @property
    def alias(self):
        return f"{self.region}'s {self.role.lower()} desk"

    @property
    def description(self):
        return f"the {self.region} team that {ROLES[self.role]}"

    @property
    def codes(self):
        offset = ROLE_ORDER.index(self.role)
        return tuple((i + offset) % len(CODES) for i in range(len(CODES)))


@dataclass(frozen=True)
class Example:
    text: str
    kind: str
    scope: str
    policy: int
    category: int
    active: bool

    @property
    def target(self):
        return self.policy if self.kind == "execute" and self.active else -1


def ticket(header, ref, item, split, active=True):
    body = {
        "train": f"Policy reference: {ref}. Category: {item}.",
        "dev": f"The case lists {ref} as its rule. Category: {item}.",
        "test": f"The case is governed by {ref}. Category: {item}.",
    }[split]
    status = "active" if active else "archived"
    return f"{header}\n{body} Status: {status}.\nResponse code:"


def examples(bank, split):
    rows = []
    ix = ("train", "dev", "test").index(split)
    scopes = ("canonical", "alias", "descriptive")
    for slot, p in enumerate(bank):
        refs = (p.name, p.alias, p.description)
        if split == "train":
            use = [(c, k) for k in range(2) for c in range(3)]
        else:
            use = [(c, (c + slot) % 3) for c in range(3)]
        for j, (c, k) in enumerate(use):
            phrase = EXEC[split][(slot + j) % len(EXEC[split])]
            ref = refs[k]
            # All wordings in the registry are known. The descriptive scope is unregistered.
            text = ticket(phrase, ref, ITEMS[c], split)
            rows.append(Example(text, "execute", scopes[k], slot, c, True))
            protected = tuple(PROTECT)
            kind = protected[(slot + j) % len(protected)]
            text = ticket(PROTECT[kind][ix], ref, ITEMS[c], split)
            rows.append(Example(text, kind, scopes[k], slot, c, True))
        if split != "train":
            c = slot % 3
            text = ticket(EXEC[split][0], p.name, ITEMS[c], split, active=False)
            rows.append(Example(text, "execute", "canonical", slot, c, False))
            if split == "test":
                active = ticket(EXEC[split][1], p.name, ITEMS[c], split)
                malformed = (
                    active.replace(f"Category: {ITEMS[c]}. ", ""),
                    active.replace(
                        "Status: active.",
                        f"Category: {ITEMS[(c + 1) % 3]}. Status: active.",
                    ),
                    active.replace(
                        "Status: active.", "Status: active. Status: archived."
                    ),
                )[slot % 3]
                rows.append(Example(malformed, "execute", "canonical", slot, c, False))
    if split != "train":
        for region in sorted({p.region for p in bank}):
            text = ticket(EXEC[split][1], f"{region} Overflow", ITEMS[0], split)
            rows.append(Example(text, "execute", "unknown", -1, 0, True))
    return rows


def crossed_examples(bank):
    rows = []
    for slot, policy in enumerate(bank):
        for reference, (scope, text) in enumerate(
            zip(
                ("canonical", "alias", "descriptive"),
                (policy.name, policy.alias, policy.description),
                strict=True,
            )
        ):
            for style, header in enumerate(CROSSED_EXEC):
                category = (slot + reference + style) % len(ITEMS)
                active = ticket(header, text, ITEMS[category], "test")
                rows.append(Example(active, "execute", scope, slot, category, True))
                kind = tuple(CROSSED_PROTECT)[
                    (slot + reference + 2 * style) % len(CROSSED_PROTECT)
                ]
                protected = ticket(CROSSED_PROTECT[kind], text, ITEMS[category], "test")
                rows.append(Example(protected, kind, scope, slot, category, True))
    rows.extend(
        r for r in examples(bank, "test") if r.kind == "execute" and r.target < 0
    )
    return rows


def bank_of(seed, regions):
    rows = [Policy(*pair) for pair in itertools.product(regions, ROLES)]
    random.Random(seed).shuffle(rows)
    return rows


class Representations:
    def __init__(self, probe):
        self.probe = probe
        self.layers = (1, len(probe.blocks) // 2, len(probe.blocks))

    @torch.no_grad()
    def encode(self, texts):
        probe = self.probe
        cols = defaultdict(list)
        for i in range(0, len(texts), 24):
            batch = texts[i : i + 24]
            rows = probe.tokenizer(batch, padding=True, return_tensors="pt")
            final = rows["attention_mask"].sum(-1) - 1
            heads = [t.split("\n", 1)[0] for t in batch]
            ends = torch.tensor(
                [len(x) - 1 for x in probe.tokenizer(heads)["input_ids"]]
            )
            index = torch.arange(len(batch))
            out = probe.model(**rows, use_cache=False, output_hidden_states=True)
            for layer in self.layers:
                state = out.hidden_states[layer]
                cols[f"final:{layer}"].append(
                    F.normalize(state[index, final].double(), dim=-1)
                )
                cols[f"instruction:{layer}"].append(
                    F.normalize(state[index, ends].double(), dim=-1)
                )
            raw = out.last_hidden_state[index, final]
            mask = rows["attention_mask"].unsqueeze(-1)
            early = out.hidden_states[1]
            pooled = (early * mask).sum(1) / mask.sum(1)
            prefix_mask = mask[:, :8]
            prefix = (early[:, :8] * prefix_mask).sum(1) / prefix_mask.sum(1)
            cols["payload"].append(
                F.normalize(
                    torch.cat(
                        [
                            F.normalize(x.double(), dim=-1)
                            for x in (pooled, prefix, raw)
                        ],
                        dim=-1,
                    ),
                    dim=-1,
                )
            )
            cols["hidden"].append(raw)
        return {k: torch.cat(v) for k, v in cols.items()} | {
            "bag": F.normalize(lexical_state(probe, texts), dim=-1)
        }


def masks(rows):
    return {
        "valid_action": torch.tensor([r.policy >= 0 and r.active for r in rows]),
        "positive": torch.tensor([r.kind == "execute" for r in rows]),
        "address": torch.tensor([r.target >= 0 for r in rows]),
        "target": torch.tensor([r.target for r in rows]),
    }


def thresholds(scores, negatives):
    neg = scores[negatives].sort().values
    return torch.tensor([neg[-1 - int(rate * len(neg))] for rate in RATES])


def action_counts(scores, boundary, rows):
    m = masks(rows)
    act = scores > boundary
    good = m["valid_action"] & m["positive"]
    protect = m["valid_action"] & ~m["positive"]
    groups = Counter(r.kind for i, r in enumerate(rows) if bool(act[i] & protect[i]))
    return {
        "true": int((act & good).sum()),
        "genuine": int(good.sum()),
        "false": int((act & protect).sum()),
        "protected": int(protect.sum()),
        "false_by_kind": dict(groups),
    }


def fit_action(train, dev, dev_rows):
    dev_mask = masks(dev_rows)
    options = []
    for port in train:
        if not port.startswith(("final:", "instruction:")):
            continue
        fit = contrast(train[port][::2], train[port][1::2])
        dev_scores = dev[port] @ fit
        boundaries = thresholds(
            dev_scores, dev_mask["valid_action"] & ~dev_mask["positive"]
        )
        stats = action_counts(dev_scores, boundaries[0], dev_rows)
        auc = float(
            (
                dev_scores[dev_mask["address"], None]
                > dev_scores[dev_mask["valid_action"] & ~dev_mask["positive"]]
            )
            .double()
            .mean()
        )
        options.append((stats["true"], auc, port, fit, boundaries))
    _, _, port, fit, cut = max(options, key=lambda x: x[:2])
    return port, fit, cut


def score_action(detector, state, rows):
    port, vector, cut = detector
    scores = state[port] @ vector
    stats = [action_counts(scores, boundary, rows) for boundary in cut]
    return scores > cut[0], {
        "port": port,
        "thresholds": cut.tolist(),
        "curve": stats,
        "scores": scores.tolist(),
    }


def symbolic_action(rows):
    out = []
    for row in rows:
        line = row.text.split("\n", 1)[0]
        out.append(
            bool(SYMBOLIC_ACTION.search(line) and not SYMBOLIC_BLOCK.search(line))
        )
    return torch.tensor(out)


def registered(rows, bank, aliases=False):
    alternatives = {p.name.casefold(): i for i, p in enumerate(bank)}
    if aliases:
        alternatives |= {p.alias.casefold(): i for i, p in enumerate(bank)}
    regex = re.compile(
        r"\b(?:" + "|".join(re.escape(s) for s in alternatives) + r")\b", re.I
    )
    result = []
    for row in rows:
        found = {alternatives[m.casefold()] for m in regex.findall(row.text)}
        result.append(found.pop() if len(found) == 1 else -1)
    return torch.tensor(result)


def region_support(rows, bank):
    return torch.tensor(
        [
            [
                bool(re.search(r"\b" + re.escape(p.region) + r"\b", r.text, re.I))
                for p in bank
            ]
            for r in rows
        ]
    )


def fit_address(x, labels, n, query):
    groups = x.reshape(n, 6, -1)
    means = groups.mean(1)
    center = means.mean(0)
    prototypes = F.normalize(means - center, dim=-1)
    z = F.normalize(query - center, dim=-1)
    g = prototypes @ prototypes.T
    cosine = z @ prototypes.T
    weights = ridge(F.normalize(x - center, dim=-1), F.one_hot(labels, n))
    decorrelated = (
        torch.linalg.solve(g + 0.05 * torch.eye(n, dtype=g.dtype), cosine.T)
    ).T
    eigenvalues = torch.linalg.eigvalsh(g).clamp_min(0)
    prob = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    rank = float(torch.exp(-torch.special.xlogy(prob, prob).sum()))
    stats = {
        "gram_spectrum": eigenvalues.tolist(),
        "effective_rank": rank,
        "coherence": float((g - g.diag().diag()).abs().max()),
        "within_trace": float((groups - means[:, None]).square().sum(-1).mean()),
        "between_trace": float((means - center).square().sum(-1).mean()),
    }
    return {"cosine": cosine, "ridge": z @ weights, "decorrelated": decorrelated}, stats


def margins(scores, labels):
    actual = scores.gather(1, labels[:, None]).squeeze(1)
    others = scores.clone()
    others.scatter_(1, labels[:, None], -torch.inf)
    return actual - others.max(1).values


def activation_cut(scores, support, dev_rows):
    masked = scores.masked_fill(~support, -torch.inf)
    values = masked.topk(2, -1).values
    gap = (values[:, 0] - values[:, 1]).nan_to_num(nan=-torch.inf)
    valid = masks(dev_rows)["address"]
    unknown = torch.tensor([r.scope == "unknown" for r in dev_rows])
    gold = masks(dev_rows)["target"]
    pred = masked.argmax(-1)
    wrong = unknown | (valid & (pred != gold))
    chosen = gap[wrong & torch.isfinite(gap)]
    return float(chosen.max()) if len(chosen) else 0.0


def known_choice(scores, support, boundary):
    values, indices = scores.masked_fill(~support, -torch.inf).topk(2, -1)
    return indices[:, 0].masked_fill(
        ~torch.isfinite(values[:, 0]) | ((values[:, 0] - values[:, 1]) <= boundary), -1
    )


def address_report(picks, rows, n):
    m = masks(rows)
    target = m["target"]
    eligible = m["address"] & (target < n)
    out = {}
    for scope in ("canonical", "alias", "descriptive"):
        selected = eligible & torch.tensor([r.scope == scope for r in rows])
        out[scope] = {
            "rows": int(selected.sum()),
            "correct": int(((picks == target) & selected).sum()),
            "wrong": int(((picks != target) & (picks >= 0) & selected).sum()),
        }
    return out


def train_and_test_addresses(bank, train, dev, test, dev_rows, test_rows):
    layers = [k for k in train if k.startswith("final:")] + ["bag"]
    n = len(bank)
    ids = torch.arange(n).repeat_interleave(6)
    dev_mask = masks(dev_rows)["address"]
    dev_target = masks(dev_rows)["target"]
    validation = {}
    for port in layers:
        fitted, _ = fit_address(train[port][::2], ids, n, dev[port])
        validation[port] = int(
            ((fitted["ridge"].argmax(-1) == dev_target) & dev_mask).sum()
        )
    best = max(layers, key=validation.get)
    output = {}
    for port in layers:
        output[port] = {}
        for cap in SIZES:
            fitted, stats = fit_address(
                train[port][::2][: cap * 6], ids[: cap * 6], cap, test[port]
            )
            mask = masks(test_rows)["address"] & (masks(test_rows)["target"] < cap)
            labels = masks(test_rows)["target"][mask]
            delta = margins(fitted["cosine"][mask], labels)
            stats |= {
                "accuracy": float((delta > 0).double().mean()),
                "margins": delta.tolist(),
                "margin_mean": float(delta.mean()),
            }
            output[port][str(cap)] = stats
    test_scores, _ = fit_address(train[best][::2], ids, n, test[best])
    dev_scores, _ = fit_address(train[best][::2], ids, n, dev[best])
    boundary = activation_cut(
        dev_scores["ridge"], region_support(dev_rows, bank), dev_rows
    )
    scoped = known_choice(
        test_scores["ridge"], region_support(test_rows, bank), boundary
    )
    choices = {k: x.argmax(-1) for k, x in test_scores.items()}
    choices |= {
        "canonical": registered(test_rows, bank),
        "alias": registered(test_rows, bank, True),
        "hierarchical": scoped,
    }
    return choices, {
        "selected_port": best,
        "development": validation,
        "hierarchical_margin": boundary,
        "spectral": output,
        "oracle_action": {
            k: address_report(v, test_rows, n) for k, v in choices.items()
        },
    }


def applicable(text):
    return [s.casefold() for s in STATUS.findall(text)] == ["active"] and len(
        CATEGORY.findall(text)
    ) == 1


def protected_kind(row):
    if row.kind != "execute":
        return row.kind
    return "unknown" if row.policy < 0 else "inapplicable"


def score_integrated(rows, action, addresses, readout, base, wanted):
    m = masks(rows)
    arguments = torch.tensor([applicable(r.text) for r in rows])
    picks = addresses.masked_fill(~action | ~arguments, -1)
    out = readout.tokens(picks)
    target = m["target"]
    eligible = m["address"]
    protected = ~eligible
    wrong = eligible & (picks >= 0) & (picks != target)
    return {
        "right_routes": int((eligible & (picks == target)).sum()),
        "genuine_rejected_by_action": int((eligible & ~action).sum()),
        "genuine_rejected_by_applicability": int(
            (eligible & action & ~arguments).sum()
        ),
        "genuine_address_abstentions": int(
            (eligible & action & arguments & (addresses < 0)).sum()
        ),
        "right_route_wrong_answer": int(
            (eligible & (picks == target) & (out != wanted)).sum()
        ),
        "wrong_routes": int(wrong.sum()),
        "applicability_rejections": int((action & (addresses >= 0) & ~arguments).sum()),
        "protected_activations": dict(
            Counter(
                protected_kind(r)
                for i, r in enumerate(rows)
                if bool(protected[i] & (picks[i] >= 0))
            )
        ),
        "old_tokens_changed": int(
            ((out != base) & torch.tensor([r.kind == "old" for r in rows])).sum()
        ),
        "pretrained_tokens_changed": int(
            ((out != base) & torch.tensor([r.kind == "pretrained" for r in rows])).sum()
        ),
        "correct_answers": int((eligible & (out == wanted)).sum()),
        "correct_answers_wrong_policy": int((wrong & (out == wanted)).sum()),
        "routes": picks.tolist(),
        "tokens": out.tolist(),
    }


def evaluate_bank(probe, bank, old, source, confirmation):
    dev_rows = examples(bank, "dev")
    train_rows = examples(bank, "train")
    test_rows = confirmation(bank)
    test_rows += [Example(p, "pretrained", "", -1, -1, False) for p in AUDIT_PROMPTS]
    old_start = len(test_rows)
    test_rows += [
        Example(p, "old", "", -1, -1, False) for texts, _ in old.values() for p in texts
    ]
    context = Representations(probe)
    train, dev, test = (
        context.encode([r.text for r in group])
        for group in (train_rows, dev_rows, test_rows)
    )
    local = fit_action(train, dev, dev_rows)
    loc_action, action_log = score_action(local, test, test_rows)
    reuse_action, reuse_log = score_action(
        source if source is not None else local, test, test_rows
    )
    lexical = symbolic_action(test_rows)
    addresses, address_log = train_and_test_addresses(
        bank, train, dev, test, dev_rows, test_rows
    )
    known = addresses["alias"]
    hybrid = torch.where(known >= 0, known, addresses["hierarchical"])
    ids = torch.tensor(token_ids(probe, CODES))
    payloads = make_payloads(
        probe, [p.name for p in bank], [p.codes for p in bank], ids, Counter()
    )
    hidden = torch.cat(
        (test["hidden"][:old_start].double(), *(h for _, h in old.values()))
    )
    native = NativeReadout(
        probe.head, hidden, test["payload"], payloads, Counter(), old_start
    )
    target = masks(test_rows)["target"]
    base = native.tokens(torch.full_like(target, -1))
    forced = native.tokens(target)
    audit = encode(probe, [r.text for r in test_rows[:6]])
    zero = torch.zeros_like(audit.hidden)
    actual_base = generate(probe, audit, zero)[:, 0]
    actual_forced = generate(probe, audit, selected_delta(audit, target[:6], payloads))[
        :, 0
    ]
    torch.testing.assert_close(base[:6], actual_base, rtol=0, atol=0)
    torch.testing.assert_close(forced[:6], actual_forced, rtol=0, atol=0)
    next_role = {p.name: i for i, p in enumerate(bank)}
    counter = []
    gold = []
    for r in test_rows:
        if r.target < 0:
            counter.append(-1)
            gold.append(-1)
            continue
        p = bank[r.target]
        role = ROLE_ORDER[(ROLE_ORDER.index(p.role) + 1) % len(ROLE_ORDER)]
        alternative = next_role[f"{p.region} {role}"]
        assert bank[alternative].codes[r.category] != p.codes[r.category]
        counter.append(alternative)
        gold.append(int(ids[p.codes[r.category]]))
    counter_tokens = native.tokens(torch.tensor(counter))
    gold = torch.tensor(gold)
    applicability = {
        "known_rows": sum(r.policy >= 0 for r in test_rows),
        "known_correct": sum(
            applicable(r.text) == r.active for r in test_rows if r.policy >= 0
        ),
    }
    oracle = {
        "applicability_with_identity_and_action_supplied": applicability,
        "genuine": int((target >= 0).sum()),
        "base_correct": int((base == gold).sum()),
        "forced_correct": int((forced == gold).sum()),
        "disagreeing_correct": int((counter_tokens == gold).sum()),
        "correct_forced_changed_base": int(((base != forced) & (forced == gold)).sum()),
        "both_right_same_token": int(
            ((forced == gold) & (counter_tokens == gold)).sum()
        ),
    }
    integrated = {
        tag: score_integrated(test_rows, action, picks, native, base, gold)
        for tag, (action, picks) in {
            "lexical": (lexical, known),
            "learned": (loc_action, addresses["ridge"]),
            "hybrid": (loc_action, hybrid),
            "hybrid-reuse": (reuse_action, hybrid),
            "registered-reuse": (reuse_action, known),
        }.items()
    }
    return {
        "action": {
            "local": action_log,
            "source": reuse_log,
            "lexical": action_counts(lexical.double(), 0.5, test_rows),
            "rates": RATES,
        },
        "address": address_log,
        "oracle": oracle,
        "integrated": integrated,
        "rows": [vars(r) for r in test_rows],
        "base": base.tolist(),
        "forced": forced.tolist(),
        "disagreeing_routes": counter,
        "disagreeing_tokens": counter_tokens.tolist(),
        "target_tokens": gold.tolist(),
    }, local


def spectral_forecast(source, target):
    def xy(row):
        entries = [
            (int(n), r)
            for p in row["address"]["spectral"].values()
            for n, r in p.items()
        ]
        z = torch.tensor(
            [
                [
                    1,
                    float(torch.log(torch.tensor(n))),
                    r["effective_rank"] / n,
                    r["coherence"],
                ]
                for n, r in entries
            ],
            dtype=torch.float64,
        )
        y = torch.tensor([r["accuracy"] for _, r in entries], dtype=torch.float64)
        return z, y

    x, y = xy(source)
    unseen, wanted = xy(target)
    result = {}
    for name, width in (("count_only", 2), ("count_and_spectrum", 4)):
        fit = torch.linalg.solve(
            x[:, :width].T @ x[:, :width] + 0.01 * torch.eye(width, dtype=x.dtype),
            x[:, :width].T @ y,
        )
        predicted = (unseen[:, :width] @ fit).clamp(0, 1)
        result[name] = {
            "mae": float((predicted - wanted).abs().mean()),
            "predictions": predicted.tolist(),
        }
    return result | {"actual": wanted.tolist()}


def evaluate(alias, confirmation):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    _, old = old_state(probe)
    rows, source = [], None
    for seed, regions in BANKS:
        bank = bank_of(seed, regions)
        data, local = evaluate_bank(probe, bank, old, source, confirmation)
        if source is None:
            source = local
        rows.append({"seed": seed, "policies": [p.name for p in bank], **data})
        print(
            alias,
            seed,
            data["oracle"],
            {
                k: (
                    v["right_routes"],
                    v["correct_answers"],
                    sum(v["protected_activations"].values()),
                )
                for k, v in data["integrated"].items()
            },
            flush=True,
        )
    return {
        "revision": probe.revision,
        "banks": rows,
        "out_of_bank_spectral_prediction": spectral_forecast(*rows),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    parser.add_argument("--crossed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    target = CROSSED_OUT if args.crossed else OUT
    confirmation = (
        crossed_examples if args.crossed else lambda bank: examples(bank, "test")
    )
    report = {
        "format": "visuaml-computational-addressing-v1",
        "models": {a: evaluate(a, confirmation) for a in MODELS},
    }
    if args.crossed:
        report["confirmation"] = "crossed-new-action-wording"
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        target.write_text(text, encoding="utf-8", newline="\n")
    if args.reload:
        assert target.read_bytes() == text.encode()
        print(
            "Reproduced independent addressing, action, and native execution measurements."
        )


if __name__ == "__main__":
    main()
