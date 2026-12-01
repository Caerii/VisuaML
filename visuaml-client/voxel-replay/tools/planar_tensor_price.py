"""Certified planar spectral-price pruning for declared tensor factors.

Theorem 1.1 and Theorem 5.3 of OpenAI's Euclidean geometry preprint
supply the price and monotonicity. This file computes exact integer
enclosures and applies that necessary condition to local restriction.
"""
from dataclasses import dataclass
from math import isqrt


@dataclass(frozen=True, slots=True)
class SharedLabel:
    sites: tuple[tuple[int, int], ...]
    alphabet: int = 2


@dataclass(frozen=True, slots=True)
class Wire:
    endpoints: tuple[tuple[int, int], tuple[int, int]]
    alphabet: int = 2


@dataclass(frozen=True, slots=True)
class PriceBounds:
    """Lower and upper numerators with denominator 2**(precision+1)."""
    lower: int
    upper: int
    precision: int

    @property
    def denominator(self):
        return 1 << (self.precision+1)


@dataclass(frozen=True, slots=True)
class PriceRejection:
    target: PriceBounds
    resource: PriceBounds

    @property
    def gap_numerator(self):
        return self.target.lower-self.resource.upper


def _points(sites):
    points = []
    for site in sites:
        if not isinstance(site, (tuple, list)) or len(site) != 2 or any(type(x) is not int for x in site):
            raise ValueError("sites must be pairs of planar integer coordinates")
        points.append(tuple(site))
    return points


def _bits(alphabet):
    if type(alphabet) is not int or alphabet < 1 or alphabet & (alphabet-1):
        raise ValueError("alphabet size must be a positive integer power of two")
    return alphabet.bit_length()-1


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _hull(sites):
    points = sorted(set(_points(sites)))
    if not points:
        raise ValueError("a shared label must have at least one site")
    if len(points) <= 2:
        return tuple(points)

    def half(ordered):
        vertices = []
        for point in ordered:
            while len(vertices) >= 2 and _cross(vertices[-2], vertices[-1], point) <= 0:
                vertices.pop()
            vertices.append(point)
        return vertices[:-1]

    return tuple(half(points) + half(reversed(points)))


def _distance_squared(a, b):
    return (a[0]-b[0])**2+(a[1]-b[1])**2


def _enclose(terms, precision):
    if type(precision) is not int or precision < 0 or precision > 4096:
        raise ValueError("precision must be an integer between 0 and 4096")
    lower = upper = 0
    for squared, weight in terms:
        scaled = squared << (2*precision)
        root = isqrt(scaled)
        lower += weight*root
        upper += weight*(root + (root*root != scaled))
    return PriceBounds(lower, upper, precision)


def _shared_terms(factors):
    for factor in factors:
        if not isinstance(factor, SharedLabel):
            raise ValueError("target factors must be declared SharedLabel instances")
        hull = _hull(factor.sites)
        weight = _bits(factor.alphabet)
        if len(hull) == 1:
            continue
        # The two-edge perimeter of a segment makes its mean width its length.
        for i, point in enumerate(hull):
            yield _distance_squared(point, hull[(i+1)%len(hull)]), weight


def _wire_terms(wires):
    for wire in wires:
        if not isinstance(wire, Wire):
            raise ValueError("resource factors must be declared Wire instances")
        endpoints = _points(wire.endpoints)
        if len(endpoints) != 2:
            raise ValueError("a wire must have two endpoints")
        yield _distance_squared(*endpoints), 2*_bits(wire.alphabet)


def shared_price(factors, *, precision=32):
    """Enclose the price of independent common-label factors."""
    return _enclose(_shared_terms(factors), precision)


def wire_price(wires, *, precision=32):
    """Enclose the price of a product of independent wires."""
    return _enclose(_wire_terms(wires), precision)


def reject_restriction(target, resource, *, precision=32):
    """Return a strict price obstruction, or None if the bound is inconclusive."""
    desired = shared_price(target, precision=precision)
    spent = wire_price(resource, precision=precision)
    if spent.upper < desired.lower:
        return PriceRejection(desired, spent)
    return None


def verify_rejection(target, resource, proof):
    """Recompute enclosures from the declared inputs before trusting a receipt."""
    if not isinstance(proof, PriceRejection) or not isinstance(proof.target, PriceBounds):
        return False
    precision = proof.target.precision
    if type(precision) is not int or not 0 <= precision <= 4096:
        return False
    expected = reject_restriction(target, resource, precision=precision)
    return expected is not None and proof == expected
