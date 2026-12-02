"""Estimate reuse savings from previously completed deployment tasks."""

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from statistics import median, quantiles


@dataclass
class ReuseSavings:
    """Compare recent searches for the nominated motif to successful reuse.

    Search samples include deadline-limited attempts. Reuse samples qualify
    only when a saved model reached the common development target.
    """

    window: int = 16
    min_reuses: int = 3
    search: dict[str, deque[float]] = field(init=False, default_factory=dict)
    direct: deque[float] = field(init=False)

    def __post_init__(self):
        if self.window < self.min_reuses or self.min_reuses < 2:
            raise ValueError("invalid timing sample requirements")
        self.direct = deque(maxlen=self.window)

    def estimate(self, motif: str) -> float | None:
        samples = self.search.get(motif)
        if not samples or len(self.direct) < self.min_reuses:
            return None
        # Compare against the upper quartile of observed successful reuse costs.
        upper = quantiles(self.direct, n=4, method="inclusive")[2]
        return max(0.0, median(samples) - upper)

    def observe(
        self, motif: str | None, seconds: float, *, searched: bool, qualified: bool
    ) -> None:
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("invalid training time")
        if searched and motif:
            self.search.setdefault(motif, deque(maxlen=self.window)).append(seconds)
        elif not searched and qualified:
            self.direct.append(seconds)
