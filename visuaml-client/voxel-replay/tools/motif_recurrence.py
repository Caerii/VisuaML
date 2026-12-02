"""A causal, discounted estimate of reuse for an individual motif."""

from dataclasses import dataclass, field


@dataclass
class MotifRecurrence:
    """Learn a per-task recurrence rate from prior nominations.

    All tasks advance the clock, including tasks that nominate no motif. The
    prior adds exposure but no positive observations, so a first nomination
    cannot buy labels. A nomination is behavioral evidence, not an admission.
    """

    decay: float = 0.92
    prior_exposure: float = 12.0
    max_reuses: float = 2.0
    exposure: float = field(init=False, default=0.0)
    hits: dict[str, float] = field(init=False, default_factory=dict)

    def __post_init__(self):
        if not 0 < self.decay < 1 or self.prior_exposure <= 0 or self.max_reuses <= 0:
            raise ValueError("invalid recurrence settings")

    def expected_reuses(self, motif: str, remaining: int) -> float:
        if remaining < 0:
            raise ValueError("remaining tasks cannot be negative")
        rate = self.hits.get(motif, 0.0) / (self.prior_exposure + self.exposure)
        return min(self.max_reuses, rate * remaining)

    def observe(self, motif: str | None) -> None:
        self.exposure = self.decay * self.exposure + 1
        self.hits = {key: self.decay * value for key, value in self.hits.items()}
        if motif is not None:
            self.hits[motif] = self.hits.get(motif, 0.0) + 1
