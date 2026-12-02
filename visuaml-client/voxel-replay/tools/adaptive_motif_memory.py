"""Recurrence windows, reversible dormancy, and quote-aware admission."""

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from statistics import median

from computational_motifs import BASE, identify, predictions
from evaluate_k_memory import LIBRARY


@dataclass
class AdaptiveMotifMemory:
    """Keep certificates when a motif goes quiet, and age its demand evidence."""

    window: int = 20
    prior_exposure: int = 8
    forecast_horizon: int = 24
    observations: deque = field(init=False)
    active: set[str] = field(default_factory=set, init=False)
    dormant: set[str] = field(default_factory=set, init=False)
    last_seen: dict[str, int] = field(default_factory=dict, init=False)
    gaps: dict[str, deque] = field(default_factory=dict, init=False)

    def __post_init__(self):
        if min(self.window, self.prior_exposure, self.forecast_horizon) <= 0:
            raise ValueError(
                "window, prior exposure and forecast horizon must be positive"
            )
        self.observations = deque(maxlen=self.window)

    def idle_limit(self, rule: str) -> float:
        gaps = self.gaps.get(rule)
        return min(self.window, max(8, 2 * median(gaps))) if gaps else 8

    def forecast(self, rule: str, step: int, remaining: int) -> float:
        if remaining < 0:
            raise ValueError("remaining horizon cannot be negative")
        last = self.last_seen.get(rule)
        if last is None or step - last > self.idle_limit(rule):
            return 0.0
        rate = self.observations.count(rule) / (
            len(self.observations) + self.prior_exposure
        )
        return min(2.0, rate * min(remaining, self.forecast_horizon))

    def observe(self, rule: str | None, step: int) -> None:
        self.observations.append(rule)
        if rule is not None:
            if rule in self.last_seen:
                gap = step - self.last_seen[rule]
                if gap <= 0:
                    raise ValueError("nominations must advance time")
                self.gaps.setdefault(rule, deque(maxlen=4)).append(gap)
            self.last_seen[rule] = step

    def sleep(self, step: int) -> tuple[str, ...]:
        quiet = tuple(
            sorted(
                rule
                for rule in self.active
                if step - self.last_seen[rule] > self.idle_limit(rule)
            )
        )
        self.active.difference_update(quiet)
        self.dormant.update(quiet)
        return quiet

    def activate(self, rule: str) -> None:
        self.active.add(rule)
        self.dormant.discard(rule)

    def catalogue(self):
        return {**BASE, **{r: LIBRARY[r] for r in sorted(self.active)}}

    def check_dormant(self, dev, vote):
        """Reactivate from two disjoint slices of already labeled development data."""
        if vote.status == "matched" or not self.dormant:
            return None
        batch, labels = dev
        if len(labels) < 2:
            return None
        mid = len(labels) // 2
        bank = {**self.catalogue(), **{r: LIBRARY[r] for r in sorted(self.dormant)}}
        nominated = identify(
            predictions(bank, batch.take(slice(0, mid))),
            labels[:mid],
            minimum=0.97,
            margin=0.09,
        ).motif
        if nominated not in self.dormant:
            return None
        checked = identify(
            predictions(bank, batch.take(slice(mid, None))),
            labels[mid:],
            minimum=1.0,
            margin=0.12,
        ).motif
        if checked != nominated:
            return None
        self.activate(checked)
        return checked


def pays_for_confirmation(
    reuses: float, saving: float | None, quote: float, labels: int
) -> bool:
    if not isfinite(quote) or quote < 0 or labels <= 0:
        raise ValueError(
            "confirmation requires a finite nonnegative quote and positive panel size"
        )
    return saving is not None and reuses * saving > quote * labels + 0.003
