"""Exact boundary queries for Boolean rules with declared monotone directions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MonotoneBoundary:
    minimal_true: tuple[int, ...]
    maximal_false: tuple[int, ...]

    @property
    def rows(self) -> tuple[int, ...]:
        return tuple(sorted((*self.minimal_true, *self.maximal_false)))


def monotone_boundary(mask: int, width: int, negative: int = 0) -> MonotoneBoundary:
    """Verify the candidate polarity and return the boundary in raw row order.

    Certification against a second rule also requires that rule to obey the
    same polarity contract. This function checks only the supplied mask.
    """
    if type(width) is not int or not 1 <= width <= 12:
        raise ValueError("Width must be between one and twelve.")
    size = 1 << width
    if type(negative) is not int or not 0 <= negative < size:
        raise ValueError("Negative polarity mask must fit the row width.")
    if type(mask) is not int or mask < 0 or mask.bit_length() > size:
        raise ValueError("Truth mask must fit the Boolean domain.")
    truth = [bool(mask & (1 << (row ^ negative))) for row in range(size)]
    atoms = tuple(1 << i for i in range(width))
    minimal, maximal = [], []
    for row, output in enumerate(truth):
        if output:
            if any(not truth[row | atom] for atom in atoms if not row & atom):
                raise ValueError("Candidate violates the declared input directions.")
            if not any(truth[row ^ atom] for atom in atoms if row & atom):
                minimal.append(row ^ negative)
        elif all(truth[row | atom] for atom in atoms if not row & atom):
            maximal.append(row ^ negative)
    return MonotoneBoundary(tuple(sorted(minimal)), tuple(sorted(maximal)))
