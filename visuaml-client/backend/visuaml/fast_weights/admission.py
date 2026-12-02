"""VisuaML fast-weight admission planner.

Cost-aware controller deciding whether to *acquire* a candidate's diagnostic
label (a purchased, non-free measurement) plus the CPU needed to select it,
against the forecast savings that label is expected to unlock.

Design rules enforced here:

* Estimates use an online mean and variance with a bounded audit trail.
  Retained observations show the latest estimate updates.
* The comparison is deliberately conservative: forecast savings are taken at a
  lower confidence bound and further discounted by a recency weight.
* Common (unavoidable) costs are *shown on both sides* of the ledger. They do
  not tilt the decision, but they never vanish from the report.
* Stale and dormant candidates are flagged, never filtered away: they stay
  visible in plans and reports with the reason attached.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterator, List, Optional, Tuple

__all__ = [
    "AuditRecord",
    "OnlineEstimate",
    "Candidate",
    "Decision",
    "AdmissionPlanner",
]


@dataclass(frozen=True)
class AuditRecord:
    """One observation, retained so an estimate can be explained."""

    tick: int
    value: float
    count: int
    mean: float

    def describe(self) -> str:
        return (
            f"t={self.tick} value={self.value:.4g} "
            f"-> n={self.count} mean={self.mean:.4g}"
        )


class OnlineEstimate:
    """Welford mean/variance with a bounded audit trail."""

    def __init__(self, audit_limit: int = 64) -> None:
        if audit_limit < 1:
            raise ValueError("audit_limit must be positive")
        self.count = 0
        self.mean = 0.0
        self._m2 = 0.0
        self.last_tick: Optional[int] = None
        self._audit: Deque[AuditRecord] = deque(maxlen=audit_limit)

    def update(self, value: float, tick: int) -> AuditRecord:
        value = float(value)
        if not math.isfinite(value) or tick < 0 or (self.last_tick is not None and tick < self.last_tick):
            raise ValueError("savings must be finite and observations chronological")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self._m2 += delta * (value - self.mean)
        self.last_tick = tick
        record = AuditRecord(tick=tick, value=value, count=self.count, mean=self.mean)
        self._audit.append(record)
        return record

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return max(0.0, self._m2 / (self.count - 1))

    @property
    def stderr(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(self.variance / self.count)

    def lower_bound(self, z: float = 1.0, min_samples: int = 3) -> float:
        """Conservative estimate: LCB, shrunk toward zero while under-sampled."""
        if not math.isfinite(z) or z < 0 or min_samples < 1:
            raise ValueError("estimate parameters must be finite and nonnegative with positive sample count")
        if self.count == 0:
            return 0.0
        bound = self.mean - z * self.stderr
        if self.count < min_samples:
            bound *= self.count / float(min_samples)
        return bound

    def audit(self) -> List[AuditRecord]:
        return list(self._audit)


@dataclass
class Candidate:
    """A unit of work whose diagnostic label may be purchased."""

    name: str
    label_cost: float = 0.0
    selection_cpu: float = 0.0
    audit_limit: int = 64
    savings: OnlineEstimate = field(init=False)
    first_tick: Optional[int] = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.savings = OnlineEstimate(audit_limit=self.audit_limit)

    @property
    def last_tick(self) -> Optional[int]:
        return self.savings.last_tick

    def acquisition_cost(self) -> float:
        """Private cost of acquiring this candidate (common cost excluded)."""
        return float(self.label_cost) + float(self.selection_cpu)

    def age(self, tick: int) -> Optional[int]:
        if self.last_tick is None:
            return None
        if tick < self.last_tick:
            raise ValueError("decision would use a future observation")
        return tick - self.last_tick


@dataclass(frozen=True)
class Decision:
    """Full, replayable verdict for one candidate at one tick."""

    name: str
    tick: int
    acquire: bool
    label_cost: float
    selection_cpu: float
    common_cost: float
    raw_savings: float
    conservative_savings: float
    recency_weight: float
    discounted_savings: float
    margin: float
    samples: int
    age: Optional[int]
    stale: bool
    dormant: bool
    reason: str

    @property
    def total_cost(self) -> float:
        """Cost side of the ledger, common cost included and visible."""
        return self.label_cost + self.selection_cpu + self.common_cost

    @property
    def total_benefit(self) -> float:
        """Benefit side, carrying the same common cost so it cancels openly."""
        return self.discounted_savings + self.common_cost

    def describe(self) -> str:
        flags = []
        if self.stale:
            flags.append("stale")
        if self.dormant:
            flags.append("dormant")
        flag_text = f" [{','.join(flags)}]" if flags else ""
        verdict = "ACQUIRE" if self.acquire else "skip   "
        return (
            f"{verdict} {self.name}{flag_text}: "
            f"benefit={self.total_benefit:.4g} "
            f"(savings={self.conservative_savings:.4g} x recency={self.recency_weight:.3g} "
            f"+ common={self.common_cost:.4g}) "
            f"cost={self.total_cost:.4g} "
            f"(label={self.label_cost:.4g} + select_cpu={self.selection_cpu:.4g} "
            f"+ common={self.common_cost:.4g}) "
            f"margin={self.margin:+.4g} n={self.samples} -- {self.reason}"
        )


class AdmissionPlanner:
    """Cost-aware acquisition controller over a set of candidates.

    Typical use::

        planner = AdmissionPlanner(common_cost=0.5)
        planner.register("conv1", label_cost=2.0, selection_cpu=0.25)
        planner.observe("conv1", savings=4.0, tick=1)
        for decision in planner.plan(tick=2):
            print(decision.describe())
    """

    def __init__(
        self,
        common_cost: float = 0.0,
        recency_half_life: float = 16.0,
        stale_after: int = 32,
        dormant_after: int = 128,
        confidence_z: float = 1.0,
        min_samples: int = 3,
        margin_required: float = 0.0,
        audit_limit: int = 64,
    ) -> None:
        if (not all(math.isfinite(v) for v in (common_cost, recency_half_life, confidence_z, margin_required))
                or min(common_cost, confidence_z, margin_required) < 0 or recency_half_life <= 0
                or min_samples < 1 or audit_limit < 1 or not 0 <= stale_after <= dormant_after):
            raise ValueError("invalid costs, recency thresholds, confidence settings, or sample limits")
        self.common_cost = float(common_cost)
        self.recency_half_life = float(recency_half_life)
        self.stale_after = int(stale_after)
        self.dormant_after = int(dormant_after)
        self.confidence_z = float(confidence_z)
        self.min_samples = int(min_samples)
        self.margin_required = float(margin_required)
        self.audit_limit = int(audit_limit)
        self._candidates: Dict[str, Candidate] = {}

    # -- registry ---------------------------------------------------------
    def register(
        self,
        name: str,
        label_cost: float = 0.0,
        selection_cpu: float = 0.0,
    ) -> Candidate:
        """Add or re-price a candidate; existing estimates are preserved."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("candidate name must be nonempty")
        if not all(math.isfinite(v) and v >= 0 for v in (label_cost, selection_cpu)):
            raise ValueError("costs must be finite and nonnegative")
        candidate = self._candidates.get(name)
        if candidate is None:
            candidate = Candidate(
                name=name,
                label_cost=label_cost,
                selection_cpu=selection_cpu,
                audit_limit=self.audit_limit,
            )
            self._candidates[name] = candidate
        else:
            candidate.label_cost = float(label_cost)
            candidate.selection_cpu = float(selection_cpu)
        return candidate

    def observe(self, name: str, savings: float, tick: int) -> AuditRecord:
        """Record realized savings for a candidate, registering it if unseen."""
        if not math.isfinite(savings) or tick < 0:
            raise ValueError("savings must be finite and observation tick nonnegative")
        candidate = self._candidates.get(name) or self.register(name)
        record = candidate.savings.update(savings, tick)
        if candidate.first_tick is None:
            candidate.first_tick = tick
        return record

    def __contains__(self, name: object) -> bool:
        return name in self._candidates

    def __len__(self) -> int:
        return len(self._candidates)

    def __iter__(self) -> Iterator[Candidate]:
        return iter(self._candidates.values())

    def audit(self, name: str) -> List[AuditRecord]:
        return self._candidates[name].savings.audit()

    # -- scoring ----------------------------------------------------------
    def recency_weight(self, age: Optional[int]) -> float:
        """Conservative decay in [0, 1]; never-observed candidates score 0."""
        if age is None:
            return 0.0
        return 0.5 ** (age / self.recency_half_life)

    def decide(self, name: str, tick: int) -> Decision:
        candidate = self._candidates[name]
        est = candidate.savings
        age = candidate.age(tick)
        stale = age is not None and age >= self.stale_after
        dormant = age is not None and age >= self.dormant_after

        raw = est.mean if est.count else 0.0
        conservative = max(0.0, est.lower_bound(self.confidence_z, self.min_samples))
        weight = self.recency_weight(age)
        discounted = conservative * weight

        margin = discounted - candidate.acquisition_cost()
        acquire = bool(est.count and margin > self.margin_required)

        if est.count == 0:
            reason = "no observations yet; savings forecast held at zero"
        elif dormant:
            reason = f"dormant for {age} ticks; recency weight {weight:.3g}"
        elif stale:
            reason = f"stale for {age} ticks; recency weight {weight:.3g}"
        elif est.count < self.min_samples:
            reason = f"under-sampled ({est.count}/{self.min_samples}); estimate shrunk"
        elif acquire:
            reason = "discounted savings clear label + selection CPU"
        else:
            reason = "discounted savings below label + selection CPU"

        return Decision(
            name=name,
            tick=tick,
            acquire=acquire,
            label_cost=float(candidate.label_cost),
            selection_cpu=float(candidate.selection_cpu),
            common_cost=self.common_cost,
            raw_savings=raw,
            conservative_savings=conservative,
            recency_weight=weight,
            discounted_savings=discounted,
            margin=margin,
            samples=est.count,
            age=age,
            stale=stale,
            dormant=dormant,
            reason=reason,
        )

    def plan(self, tick: int) -> List[Decision]:
        """Decisions for *every* candidate, best margin first.

        Stale and dormant candidates are kept in the result (flagged), so a
        caller can see what was considered and why it lost.
        """
        decisions = [self.decide(name, tick) for name in self._candidates]
        decisions.sort(key=lambda d: (-d.margin, d.name))
        return decisions

    def acquisitions(self, tick: int, budget: Optional[float] = None) -> List[Decision]:
        """Positive-margin decisions, optionally truncated to a cost budget.

        The budget is charged the private acquisition cost (label + selection
        CPU); the common cost is incurred regardless and so is not charged per
        candidate here, though it stays visible on each decision.
        """
        if budget is not None and (not math.isfinite(budget) or budget < 0):
            raise ValueError("budget must be finite and nonnegative")
        chosen: List[Decision] = []
        spent = 0.0
        for decision in self.plan(tick):
            if not decision.acquire:
                continue
            private = decision.label_cost + decision.selection_cpu
            if budget is not None and spent + private > budget:
                continue
            spent += private
            chosen.append(decision)
        return chosen

    def ledger(self, tick: int) -> Tuple[float, float]:
        """(total benefit, total cost) for the acquisitions at ``tick``."""
        chosen = self.acquisitions(tick)
        benefit = self.common_cost + sum(d.discounted_savings for d in chosen)
        cost = self.common_cost + sum(d.label_cost + d.selection_cpu for d in chosen)
        return benefit, cost

    def report(self, tick: int) -> str:
        lines = [
            f"admission plan @ t={tick} "
            f"(common_cost={self.common_cost:.4g}, half_life={self.recency_half_life:.4g})"
        ]
        decisions = self.plan(tick)
        lines.extend("  " + d.describe() for d in decisions)
        if not decisions:
            lines.append("  (no candidates registered)")
        return "\n".join(lines)
