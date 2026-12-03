"""Certify a fixed recurrent block as a scalar map on an invariant line."""

from dataclasses import dataclass
from fractions import Fraction

from .recurrent_line import Affine, LineRestriction, Region, restrict_schedule


class LineClosureError(ValueError):
    """The chosen block leaves the state line or its parameter interval."""


@dataclass(frozen=True, slots=True)
class ClosedLineBlock:
    line: tuple[Affine, ...]
    readout: LineRestriction

    @property
    def lipschitz_bound(self):
        return max(abs(region.state[0].slope) for region in self.readout.regions)


def compile_closed_line_block(transition, initial, controls, lower=0, upper=1, *, max_regions=1024):
    """Extract a scalar block only if all its output maps stay on the input line."""
    initial, controls = tuple(initial), tuple(controls)
    if not controls:
        raise ValueError("Expected a nonempty control block.")
    pivot = max(range(len(initial)), key=lambda axis: abs(initial[axis].slope), default=None)
    if pivot is None or initial[pivot].slope == 0:
        raise ValueError("Expected a nonconstant state line.")
    scale, shift = initial[pivot].slope, initial[pivot].offset
    full = restrict_schedule(transition, initial, controls, lower, upper, max_regions=max_regions)
    lo, hi = full.regions[0].lower, full.regions[-1].upper
    projected = []
    for region in full.regions:
        axis = region.state[pivot]
        parameter = Affine(axis.slope / scale, (axis.offset - shift) / scale)
        lifted = tuple(Affine(coord.slope * parameter.slope, coord(parameter.offset)) for coord in initial)
        if lifted != region.state:
            raise LineClosureError("A block output leaves the initial state line.")
        if not (lo <= parameter(region.lower) <= hi and lo <= parameter(region.upper) <= hi):
            raise LineClosureError("A block output leaves the parameter interval.")
        projected.append(Region(region.lower, region.upper, (parameter,)))
    return ClosedLineBlock(initial, LineRestriction(tuple(projected), full.counts))
