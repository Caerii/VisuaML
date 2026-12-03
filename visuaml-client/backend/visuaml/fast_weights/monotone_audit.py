"""Exact boundary queries for Boolean rules with declared monotone directions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MonotoneBoundary:
    minimal_true: tuple[int, ...]
    maximal_false: tuple[int, ...]

    @property
    def rows(self) -> tuple[int, ...]:
        return tuple(sorted((*self.minimal_true, *self.maximal_false)))


def compose_boundaries(left: MonotoneBoundary, right: MonotoneBoundary,
                       width: int, operation: str, negative: int = 0) -> MonotoneBoundary:
    """Compose complete signed boundaries that share one polarity contract."""
    if type(width) is not int or width < 1:
        raise ValueError("Width must be positive.")
    limit = 1 << width
    if type(negative) is not int or not 0 <= negative < limit:
        raise ValueError("Negative polarity mask must fit the row width.")
    if operation not in ("and", "or"):
        raise ValueError("Operation must be 'and' or 'or'.")
    for boundary in (left, right):
        if not isinstance(boundary, MonotoneBoundary) or any(
                type(row) is not int or not 0 <= row < limit for row in boundary.rows):
            raise ValueError("Boundary rows must fit the row width.")

    def normalized(rows):
        return tuple(row ^ negative for row in rows)

    def minimize(rows, smallest):
        ordered = sorted(set(rows), key=lambda row: (row.bit_count(), row), reverse=not smallest)
        result = []
        for row in ordered:
            if not any((other & row == other) if smallest else (other & row == row)
                       for other in result):
                result.append(row)
        return result

    lt, lf = normalized(left.minimal_true), normalized(left.maximal_false)
    rt, rf = normalized(right.minimal_true), normalized(right.maximal_false)
    if operation == "and":
        positives = minimize((a | b for a in lt for b in rt), True)
        negatives = minimize((*lf, *rf), False)
    else:
        positives = minimize((*lt, *rt), True)
        negatives = minimize((a & b for a in lf for b in rf), False)
    return MonotoneBoundary(tuple(sorted(row ^ negative for row in positives)),
                            tuple(sorted(row ^ negative for row in negatives)))


def conjunction_boundary(width: int, required: int, negative: int = 0) -> MonotoneBoundary:
    """Construct the boundary of a signed conjunction without enumerating rows.

    Required bits refer to inputs after reversing the declared negative bits.
    The empty conjunction is true for every input.
    """
    if type(width) is not int or width < 1:
        raise ValueError("Width must be positive.")
    limit = 1 << width
    if any(type(value) is not int or not 0 <= value < limit for value in (required, negative)):
        raise ValueError("Input masks must fit the row width.")
    top = limit - 1
    maximal = tuple(sorted(((top ^ (1 << i)) ^ negative)
                           for i in range(width) if required & (1 << i)))
    return MonotoneBoundary((required ^ negative,), maximal)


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
