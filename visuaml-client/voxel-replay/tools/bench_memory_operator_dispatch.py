"""Compare causal evidence purchases for a bounded executable memory portfolio."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter

import numpy as np

import computational_motifs
from computational_motifs import BASE, EventBatch
import motif_recurrence
from motif_recurrence import MotifRecurrence


OPERATORS = ("first", "last", "sum", "recent_last", "conditional_last", "mixed")
LEGACY_ARMS = ("last", "symbolic_spec", "symbolic_search", "halving", "frozen", "growing")
ARMS = (*LEGACY_ARMS, "symbolic_active", "sham")
SEEDS = (84503, 84617, 84781, 84947, 85159, 85513)
STEPS = 48
LABEL_BUDGET = 16
GUARD_LABELS = 2
DISCOVERY_LABELS = 8
CONFIRM_LABELS = 4
CONFIRM_TASKS = 2
SIGNAL = {rule: index % 3 for index, rule in enumerate(OPERATORS)}
FAMILIES = {signal: tuple(rule for rule in OPERATORS if SIGNAL[rule] == signal) for signal in range(3)}


def generate(rng, n, width):
    return EventBatch(rng.integers([0, 0, 0], [4, 8, 2], size=(n, width, 3)),
                      np.column_stack((rng.integers(4, size=n), np.zeros(n, dtype=int))))


def reference(rule, batch):
    result = []
    for events, (key, _) in zip(batch.events, batch.query, strict=True):
        eligible = [int(v) for i, (k, v, allowed) in enumerate(events)
                    if k == key and (rule != "conditional_last" or allowed)
                    and (rule != "recent_last" or i >= len(events) - 3)]
        if rule == "sum":
            result.append(sum(eligible) % 8)
        elif not eligible:
            result.append(0)
        else:
            first = rule == "first" or (rule == "mixed" and key % 2 == 0)
            result.append(eligible[0] if first else eligible[-1])
    return np.asarray(result)


def apply(rule, batch):
    if rule == "mixed":
        return np.where(batch.query[:, 0] % 2 == 0, BASE["first"].apply(batch), BASE["last"].apply(batch))
    return BASE[rule].apply(batch)


class MeteredLabels:
    """Make the identical example pool available to each policy; charge once per label."""

    def __init__(self, rule, pool):
        self.rule = rule
        self.pool = pool
        self.bought = {}

    def get(self, indices):
        indices = tuple(indices)
        missing = set(indices) - self.bought.keys()
        if len(self.bought) + len(missing) > LABEL_BUDGET or any(i not in range(LABEL_BUDGET) for i in indices):
            raise AssertionError("policy exceeded the common label cap")
        for i in sorted(missing):
            self.bought[i] = int(reference(self.rule, self.pool.take(slice(i, i + 1)))[0])
        return np.asarray([self.bought[i] for i in indices])


def graded(names, pool, get, low, high):
    examples = pool.take(slice(low, high))
    labels = get(range(low, high))
    return {name: int(np.count_nonzero(apply(name, examples) == labels)) for name in names}


class RoutingHistory:
    def __init__(self):
        self.recurrence = MotifRecurrence()
        self.certified = {signal: deque(maxlen=10) for signal in FAMILIES}
        self.paid_quotes = deque(maxlen=24)
        self.discovery_sizes = deque(maxlen=24)
        self.step = -1

    def confirmations(self, signal, rule):
        return sum(confirmed == rule for _, confirmed in self.certified[signal])

    def retrieve(self, signal):
        common = Counter(rule for _, rule in self.certified[signal] if rule is not None).most_common(2)
        if common and common[0][1] >= CONFIRM_TASKS and (len(common) == 1 or common[0][1] > common[1][1]):
            return common[0][0]
        return None

    def confirmation_quote(self, signal, rule, quote, remaining):
        need = max(0, CONFIRM_TASKS - self.confirmations(signal, rule))
        expected_reuses = self.recurrence.expected_reuses(rule, remaining)
        # Only past paid label prices enter the forecast. The current quote
        # can lower the estimate, but cannot turn a past cheap opportunity
        # into a hypothetical expensive saving.
        low_quote = min(quote, float(np.quantile(self.paid_quotes, .25))) if self.paid_quotes else 0.
        diagnostic_labels = min(DISCOVERY_LABELS, min(self.discovery_sizes, default=0))
        saved_labels = max(0, diagnostic_labels - GUARD_LABELS)
        value = expected_reuses * saved_labels * low_quote
        burden = need * CONFIRM_LABELS * quote
        buy = need > 0 and value > burden
        return {"confirmations_needed": need, "forecast_reuses": expected_reuses, "low_quote": low_quote,
                "saved_labels": saved_labels, "forecast_saving": value, "confirmation_burden": burden,
                "buy": buy, "higher_quote_veto": need > 0 and not buy and value > need*CONFIRM_LABELS*low_quote}

    def observe(self, step, signal, nominated, confirmed, quote, bought, diagnostic_labels):
        if step != self.step + 1 or (confirmed is not None and confirmed != nominated):
            raise AssertionError("certification requires a distinct task and its own diagnostic nomination")
        self.step = step
        self.recurrence.observe(nominated)
        self.certified[signal].append((step, confirmed))
        if bought:
            self.paid_quotes.append(quote)
        if diagnostic_labels:
            self.discovery_sizes.append(diagnostic_labels)


@dataclass
class Decision:
    operator: str
    path: str
    nomination: str | None = None
    confirmation: str | None = None
    diagnostic_labels: int = 0
    forecast: dict | None = None
    proposal: str | None = None


def choose(arm, history, prior, pool, get, signal, quote, remaining):
    family = FAMILIES[signal]
    if arm == "last":
        return Decision("last", "fixed")
    if arm == "symbolic_active":
        left, right = family
        a, b = apply(left, pool), apply(right, pool)
        different = np.flatnonzero(a != b)
        if len(different):
            i = int(different[0])
            label = get((i,))[0]
            assert label in (a[i], b[i])
            return Decision(left if label == a[i] else right, "active_disagreement", diagnostic_labels=1)
        # Every available example has the same predicted value. This caller
        # reports ambiguity instead of paying for an uninformative label.
        return Decision(left, "ambiguous_pool")
    if arm == "halving":
        for stop in (2, 6, 12, LABEL_BUDGET):
            grade = graded(family, pool, get, 0, stop)
            a, b = (grade[name] for name in family)
            if a != b:
                return Decision(family[0] if a > b else family[1], "halving", diagnostic_labels=stop)
        return Decision(family[0], "ambiguous_pool", diagnostic_labels=LABEL_BUDGET)

    proposal = family[0] if arm == "frozen" else prior if arm in ("growing", "sham") else None
    if arm == "sham" and proposal is not None:
        proposal = next(name for name in family if name != proposal)
    start = 0
    if arm in ("growing", "frozen", "sham") and proposal is not None:
        if graded((proposal,), pool, get, 0, GUARD_LABELS)[proposal] == GUARD_LABELS:
            return Decision(proposal, "guard_pass", proposal=proposal)
        start = GUARD_LABELS
    stop = start + DISCOVERY_LABELS
    grades = graded(family, pool, get, start, stop)
    best = max(grades, key=grades.get)
    if list(grades.values()).count(grades[best]) != 1:
        extra = graded(family, pool, get, stop, LABEL_BUDGET)
        best = max(extra, key=extra.get)
        path = "ambiguous_pool" if len(set(extra.values())) == 1 else "tie_break"
        return Decision(best, path, diagnostic_labels=LABEL_BUDGET-start, proposal=proposal)
    decision = Decision(best, "searched", diagnostic_labels=DISCOVERY_LABELS, proposal=proposal)
    if arm == "growing":
        assert grades[best] == DISCOVERY_LABELS
        decision.nomination = best
        forecast = history.confirmation_quote(signal, best, quote, remaining)
        decision.forecast = forecast
        if forecast["buy"]:
            confirmation = graded((best,), pool, get, stop, stop + CONFIRM_LABELS)
            if confirmation[best] == CONFIRM_LABELS:
                decision.confirmation = best
    return decision


def stream_rules(rng, scarce):
    early, late = OPERATORS[:3], OPERATORS[3:]
    order = [str(rng.choice(early)) for _ in range(STEPS // 2)]
    order += [str(rng.choice(late)) for _ in range(STEPS // 2)]
    if scarce:
        order[::3] = rng.choice(OPERATORS, len(order[::3])).tolist()
    return order


def digest_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def simulate(seed, scarce):
    rng = np.random.default_rng([seed, int(scarce)])
    schedule = np.random.default_rng([seed, int(scarce), 913])
    rules = stream_rules(rng, scarce)
    start = perf_counter()
    witness = generate(rng, 128, 16)
    for name in OPERATORS:
        np.testing.assert_array_equal(apply(name, witness), reference(name, witness))
    catalogue_cost = perf_counter() - start
    history = RoutingHistory()
    specimen = sha256()
    rows = []
    for i, rule in enumerate(rules):
        width = (12, 24, 48)[i % 3]
        pool = generate(rng, LABEL_BUDGET, width)
        test = generate(rng, 96, width)
        # Preserve the old fixture RNG's draw sequence; schedule the new
        # comparator arms with a separate generator.
        rng.permutation(LEGACY_ARMS)
        quote = 0.0005 if i < STEPS//2 or not scarce else 0.003
        signal = SIGNAL[rule]
        expected = reference(rule, test)
        specimen.update(encode([rule, quote, width, pool.events.tolist(), pool.query.tolist(),
                                test.events.tolist(), test.query.tolist()]))
        start = perf_counter()
        prior = history.retrieve(signal)
        routing_cost = perf_counter() - start
        for arm in map(str, schedule.permutation(ARMS)):
            labels = MeteredLabels(rule, pool)
            start = perf_counter()
            decision = (Decision(rule, "specified") if arm == "symbolic_spec"
                        else choose(arm, history, prior, pool, labels.get, signal, quote, STEPS - i - 1))
            if arm == "growing":
                history.observe(i, signal, decision.nomination, decision.confirmation, quote,
                                labels.bought, decision.diagnostic_labels)
            outputs = apply(decision.operator, test)
            wall = perf_counter() - start
            if arm in ("growing", "sham"):
                # Both policies depend on this same causal snapshot; charge it
                # to each as if the comparison ran the policies separately.
                wall += routing_cost
            rows.append({
                "seed": seed, "sparse_and_price_shift": scarce, "step": i, "rule": rule, "family": signal,
                "policy": arm, "path": decision.path, "choice": decision.operator,
                "correct": int((outputs == expected).sum()), "count": len(test.events),
                "labels": len(labels.bought), "quote": quote,
                "online_seconds": wall, "catalogue_seconds": catalogue_cost if i == 0 and arm != "last" else 0.,
                "proposal": decision.proposal,
                "nomination": decision.nomination, "confirmed": decision.confirmation, "forecast": decision.forecast,
            })
    return rows, specimen.hexdigest()


def summarize(group):
    streams = len({row["seed"] for row in group})
    paid = sum(row["labels"] * row["quote"] for row in group) / streams
    online = sum(row["online_seconds"] for row in group) / streams
    catalogue = sum(row["catalogue_seconds"] for row in group) / streams
    return {
        "accuracy": sum(row["correct"] for row in group) / sum(row["count"] for row in group),
        "operator_accuracy": mean(row["choice"] == row["rule"] for row in group),
        "mean_stream_seconds": paid + online + catalogue,
        "mean_online_seconds": online, "mean_catalogue_seconds": catalogue, "mean_paid_evidence_units": paid,
        "mean_labels_per_task": mean(row["labels"] for row in group),
        "maximum_labels_per_task": max(row["labels"] for row in group),
        "reuse_calls": sum(row["path"] == "guard_pass" for row in group),
        "false_guard_passes": sum(row["path"] == "guard_pass" and row["choice"] != row["rule"] for row in group),
        "confirmation_purchases": sum(bool(row["forecast"] and row["forecast"]["buy"]) for row in group),
        "confirmations": sum(row["confirmed"] is not None for row in group),
        "higher_quote_vetoes": sum(bool(row["forecast"] and row["forecast"]["higher_quote_veto"]) for row in group),
    }


def run():
    rows, specimens = [], []
    for seed in SEEDS:
        for scarce in (False, True):
            stream, specimen = simulate(seed, scarce)
            rows.extend(stream)
            specimens.append({"seed": seed, "sparse_and_price_shift": scarce, "sha256": specimen})
    summary, paired = {}, {}
    for mode, scarce in (("turnover", False), ("sparse_price_shift", True)):
        selected = [row for row in rows if row["sparse_and_price_shift"] == scarce]
        summary[mode] = {}
        for phase in ("all", "before_turnover", "after_turnover"):
            phase_rows = [row for row in selected if phase == "all" or
                          (row["step"] < STEPS//2) == (phase == "before_turnover")]
            summary[mode][phase] = {arm: summarize([row for row in phase_rows if row["policy"] == arm]) for arm in ARMS}
        paired[mode] = []
        for seed in SEEDS:
            parts = {arm: summarize([row for row in selected if row["seed"] == seed and row["policy"] == arm])
                     for arm in ARMS}
            paired[mode].append({
                "seed": seed,
                "growing_minus": {other: {key: parts["growing"][key] - parts[other][key]
                                          for key in ("accuracy", "operator_accuracy", "mean_stream_seconds",
                                                      "mean_paid_evidence_units")}
                                  for other in ("frozen", "sham", "symbolic_search", "symbolic_active", "halving")},
            })
    return {
        "protocol": {
            "version": 2, "operators": OPERATORS, "signal": SIGNAL, "families": FAMILIES,
            "arms": ARMS, "seeds": SEEDS, "steps": STEPS, "turnover_step": STEPS//2, "label_cap": LABEL_BUDGET,
            "guard_labels": GUARD_LABELS, "confirmation_labels": CONFIRM_LABELS, "distinct_confirmations": CONFIRM_TASKS,
            "known_rule_upper_bound": "symbolic_spec is given the actual operator and is not a black-box competitor",
            "public_signal": "synthetic family code reduces the six-rule catalogue to two candidates; all search and routing arms receive it",
            "cost": "measured local CPU seconds plus simulated evidence quote units on a seconds scale; catalogue charged at stream start",
            "sham": "same growing snapshot available before the task; routes to other in-family rule and contributes no evidence to growing",
            "guard": "finite two-label agreement, not an equivalence proof",
        },
        "provenance": {
            "runner_sha256": digest_file(__file__), "primitives_sha256": digest_file(computational_motifs.__file__),
            "recurrence_sha256": digest_file(motif_recurrence.__file__), "python": platform.python_version(),
            "numpy": np.__version__, "platform": platform.platform(), "specimens": specimens,
        },
        "rows": rows, "summary": summary, "paired_stream_differences": paired,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8")
