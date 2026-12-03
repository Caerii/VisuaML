"""Exact line restrictions for fixed input schedules in affine–ReLU recurrences."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class Affine:
    slope: Fraction
    offset: Fraction

    def __post_init__(self):
        object.__setattr__(self, "slope", Fraction(self.slope))
        object.__setattr__(self, "offset", Fraction(self.offset))

    def __call__(self, parameter):
        return self.slope * parameter + self.offset


def combine(weights, maps):
    return Affine(sum(w * f.slope for w, f in zip(weights, maps, strict=True)),
                  sum(w * f.offset for w, f in zip(weights, maps, strict=True)))


@dataclass(frozen=True, slots=True)
class RecurrentReLU:
    """Maps `[state, scalar input, 1]` through a skip path and a rectified branch."""

    skip: tuple[tuple[Fraction, ...], ...]
    gates: tuple[tuple[Fraction, ...], ...]
    mix: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self):
        for name in ("skip", "gates", "mix"):
            rows = tuple(tuple(Fraction(value) for value in row) for row in getattr(self, name))
            object.__setattr__(self, name, rows)
        n = len(self.skip)
        if not n or len(self.mix) != n or any(len(row) != n+2 for row in (*self.skip, *self.gates)):
            raise ValueError("Skip and gate rows must consume state coordinates, one input, and a constant.")
        if any(len(row) != len(self.gates) for row in self.mix):
            raise ValueError("Each output must have one mixing coefficient per gate.")

    def step(self, state, control):
        """Evaluate a single transition with rational state and control values."""
        inputs = tuple(Fraction(value) for value in (*state, control, 1))
        active = tuple(max(Fraction(0), sum(w*x for w, x in zip(row, inputs, strict=True))) for row in self.gates)
        return tuple(sum(w*x for w, x in zip(skip, inputs, strict=True)) +
                     sum(w*h for w, h in zip(mix, active, strict=True))
                     for skip, mix in zip(self.skip, self.mix, strict=True))

    def _restrict(self, state, control):
        inputs = (*state, Affine(0, control), Affine(0, 1))
        return (tuple(combine(row, inputs) for row in self.skip),
                tuple(combine(row, inputs) for row in self.gates))


@dataclass(frozen=True, slots=True)
class Region:
    lower: Fraction
    upper: Fraction
    state: tuple[Affine, ...]

    def value(self, parameter):
        return tuple(line(parameter) for line in self.state)


@dataclass(frozen=True, slots=True)
class StepCounts:
    gate_regions: int
    output_regions: int


@dataclass(frozen=True, slots=True)
class LineRestriction:
    regions: tuple[Region, ...]
    counts: tuple[StepCounts, ...]

    def __call__(self, parameter):
        t = Fraction(parameter)
        if not self.regions[0].lower <= t <= self.regions[-1].upper:
            raise ValueError("Parameter lies outside the compiled interval.")
        index = bisect_right(self.regions, t, key=lambda region: region.lower) - 1
        return self.regions[index].value(t)


class RegionLimitExceeded(RuntimeError):
    """Exact expansion exceeded the explicit intermediate region budget."""

    def __init__(self, step, limit):
        self.step = step
        self.limit = limit
        super().__init__(f"Recurrent step {step} exceeds the {limit}-region expansion budget.")


def restrict_schedule(transition, initial, controls, lower=0, upper=1, *, max_regions=10000):
    """Expand gate preimages, then coalesce adjacent identical state maps.

    Coalescing preserves the entire recurrent state and every later output
    under the fixed controls. Per-step counts record gate subdivisions before
    coalescing. They do not represent all distinct historical itineraries.
    """
    lower, upper = Fraction(lower), Fraction(upper)
    initial = tuple(initial)
    if lower >= upper or len(initial) != len(transition.skip):
        raise ValueError("Expected a nonempty interval and one affine line per state coordinate.")
    if type(max_regions) is not int or max_regions < 1:
        raise ValueError("Region budget must be a positive integer.")
    regions = [Region(lower, upper, initial)]
    counts = []
    zero = Affine(0, 0)
    for step, control in enumerate(controls, start=1):
        next_regions = []
        expanded = 0
        for region in regions:
            skip, gates = transition._restrict(region.state, control)
            roots = {-gate.offset / gate.slope for gate in gates if gate.slope}
            borders = [region.lower, *(x for x in sorted(roots) if region.lower < x < region.upper), region.upper]
            expanded += len(borders) - 1
            if expanded > max_regions:
                raise RegionLimitExceeded(step, max_regions)
            for left, right in zip(borders, borders[1:]):
                middle = (left + right)/2
                live = tuple(gate if gate(middle) > 0 else zero for gate in gates)
                mixed = (combine(row, live) for row in transition.mix)
                state = tuple(Affine(a.slope+b.slope, a.offset+b.offset)
                              for a, b in zip(skip, mixed, strict=True))
                if next_regions and next_regions[-1].state == state:
                    left = next_regions.pop().lower
                next_regions.append(Region(left, right, state))
        regions = next_regions
        counts.append(StepCounts(expanded, len(regions)))
    return LineRestriction(tuple(regions), tuple(counts))
