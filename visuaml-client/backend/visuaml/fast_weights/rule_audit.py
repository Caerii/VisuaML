"""Plan label queries for a three-input rule with a finite error prior."""

from dataclasses import dataclass
from functools import lru_cache


ROWS = 8
MASK_COUNT = 1 << ROWS


@dataclass(frozen=True)
class AuditPlan:
    order: tuple[int, ...]
    undetected_weight: int
    label_weight: int


def optimal_audit(weights, budget):
    """Minimize missed error weight, then expected label cost with early rejection.

    Entry e is the weight of the hypothesis that the candidate disagrees
    exactly on the rows set in e. Weight zero is permitted. A correct candidate
    uses index zero. One label either rejects or continues along a unique path.
    """
    weights = tuple(weights)
    if (len(weights) != MASK_COUNT or any(type(w) is not int or w < 0 for w in weights)
            or not any(weights)):
        raise ValueError("Expected 256 nonnegative integer weights with positive total.")
    if type(budget) is not int or not 0 <= budget <= ROWS:
        raise ValueError("Audit budget must lie between zero and eight.")

    # A survivor's error mask is a subset of the unqueried rows. Precompute
    # all subset weights so the search does not rescan the prior per state.
    subset_weights = list(weights)
    for row in range(ROWS):
        bit = 1 << row
        for mask in range(MASK_COUNT):
            if mask & bit:
                subset_weights[mask] += subset_weights[mask ^ bit]

    @lru_cache(maxsize=None)
    def solve(seen, remaining):
        live = subset_weights[(MASK_COUNT - 1) ^ seen]
        if remaining == 0:
            return live - weights[0], 0, ()
        return min((missed, live + labels, (row, *order))
                   for row in range(ROWS) if not seen & (1 << row)
                   for missed, labels, order in (solve(seen | (1 << row), remaining - 1),))

    missed, labels, order = solve(0, budget)
    return AuditPlan(order, missed, labels)


def run_audit(order, disagrees):
    """Return labels spent and the first counterexample, if any."""
    for tried, row in enumerate(order, start=1):
        if disagrees(row):
            return tried, row
    return len(order), None


def counterfactual_errors(candidate):
    """Derive error masks from input omission, negation and swaps."""
    def transform(rewrite):
        changed = sum(((candidate >> rewrite(row)) & 1) << row for row in range(ROWS))
        return candidate ^ changed

    errors = set()
    for bit in (1, 2, 4):
        errors.add(transform(lambda row: row & ~bit))
        errors.add(transform(lambda row: row | bit))
        errors.add(transform(lambda row: row ^ bit))
    for a, b in ((1, 2), (1, 4), (2, 4)):
        errors.add(transform(lambda row: row if bool(row & a) == bool(row & b) else row ^ (a | b)))
    return errors - {0}
