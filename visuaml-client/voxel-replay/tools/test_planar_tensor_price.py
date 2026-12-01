"""Replay the planar spectral-price pruning benchmark and independent oracle."""
from dataclasses import asdict, replace
from decimal import Decimal, localcontext
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import unittest

from planar_tensor_price import (
    SharedLabel, Wire, reject_restriction, shared_price, verify_rejection, wire_price,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "planar-tensor-price.json"


def supporting_perimeter(points):
    """Independent small-input perimeter using all supporting vertex pairs."""
    points = sorted(set(points))
    if len(points) < 2:
        return Decimal(0)

    def perpendicular(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

    def distance(a, b):
        return Decimal(sum((x-y)**2 for x, y in zip(a, b, strict=True))).sqrt()

    perimeter = Decimal(0)
    for a, b in combinations(points, 2):
        signs = {perpendicular(a, b, point) for point in points}
        if min(signs) < 0 < max(signs):
            continue
        if any(perpendicular(a, b, point) == 0 and sum((x-u)*(x-v) for x, u, v in zip(point, a, b, strict=True)) > 0
               for point in points):
            continue
        perimeter += distance(a, b)*(2 if signs == {0} else 1)
    return perimeter


def connects_target(target, wires):
    """Decide exact single-bit common-label restriction via components.

    Across a cut that disconnects target sites, the resource has rank one
    and the common label has rank two. If connected, equality at vertices
    of a spanning tree copies the bit. The price code does not use this.
    """
    reachable = {target[0]}
    for _ in range(len(wires)):
        for wire in wires:
            a, b = wire.endpoints
            if a in reachable or b in reachable:
                reachable.update((a, b))
    return all(point in reachable for point in target)


def brute_copy_tree(target, wires):
    """Contract binary edge labels using an independent assignment oracle."""
    outputs = {}
    for bits in product((0, 1), repeat=len(wires)):
        local = {}
        for wire, bit in zip(wires, bits, strict=True):
            for point in wire.endpoints:
                local.setdefault(point, set()).add(bit)
        if any(len(values) != 1 for values in local.values()):
            continue
        seen = tuple(next(iter(local[point])) for point in target)
        outputs[seen] = outputs.get(seen, 0)+1
    return outputs


def search():
    fixtures = {
        "square-with-center": ((0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (8, 2)),
        "irregular-with-relays": ((0, 0), (5, 1), (1, 5), (1, 1), (-2, 2), (8, 2)),
        "collinear-with-relays": ((0, 0), (2, 2), (5, 5), (1, 1), (8, 8), (2, 6)),
    }
    counts = {}
    for name, points in fixtures.items():
        targets = points[:4] if name.startswith("square") else points[:3]
        factors = (SharedLabel(targets),)
        pool = tuple(Wire(edge) for edge in combinations(points, 2))
        total = rejected = impossible = feasible = 0
        witness = None
        for size in range(5):
            for graph in combinations(pool, size):
                total += 1
                success = connects_target(targets, graph)
                feasible += success
                impossible += not success
                price = reject_restriction(factors, graph)
                if price is not None:
                    assert not success and verify_rejection(factors, graph, price)
                    rejected += 1
                    if witness is None and graph:
                        witness = {"wires": [asdict(wire) for wire in graph], "certificate": asdict(price)}
        assert witness is not None
        counts[name] = {"target": list(map(list, targets)), "candidates": total, "price_rejected": rejected,
                        "oracle_impossible": impossible, "oracle_feasible": feasible,
                        "inconclusive_impossible": impossible-rejected, "example_rejection": witness}
    return counts


def build_receipt():
    sites = ((0, 0), (4, 0), (4, 4), (0, 4))
    center = (2, 2)
    ring = tuple(Wire(edge) for edge in zip(sites, sites[1:]+sites[:1], strict=True))
    ties = (Wire((sites[0], sites[1])), Wire((sites[2], sites[3])))
    # Both sides contain demanded sites and no wire crosses this cut.
    cut = set(sites[:2])
    cross_capacity = sum((a in cut) != (b in cut) for a, b in (wire.endpoints for wire in ties))
    assert cross_capacity == 0 and any(point not in cut for point in sites)
    equal_target = shared_price((SharedLabel(sites),))
    equal_resource = wire_price(ties)
    assert equal_target == equal_resource and not connects_target(sites, ties)
    assert reject_restriction((SharedLabel(sites),), ties) is None
    return {
        "format": "visuaml-planar-spectral-price-v1",
        "source_theorems": ["Theorem 1.1", "Theorem 5.3"],
        "limits": {"placement": "planar integer coordinates", "resource": "independent wires",
                   "target": "independent common-label factors", "alphabet": "positive powers of two"},
        "same_sites": {"sites": sites, "shared": asdict(equal_target),
                       "shared_plus_interior_copy": asdict(shared_price((SharedLabel(sites+(center,)),))),
                       "independent_wires": [asdict(wire) for wire in ring],
                       "independent_price": asdict(wire_price(ring))},
        "cut_counterexample": {"candidate": [asdict(wire) for wire in ties],
                               "shared_and_resource_price": asdict(equal_target),
                               "left_sites": sorted(cut), "binary_crossing_capacity": cross_capacity,
                               "required_binary_crossing_capacity": 1, "price_filter": "inconclusive"},
        "fixtures": search(),
    }


class PlanarPriceTests(unittest.TestCase):
    def test_degenerate_and_scaled_irrational(self):
        line = ((0, 0), (1, 1), (2, 2), (0, 0))
        for precision in (0, 4, 64):
            bound = shared_price((SharedLabel(line, 8),), precision=precision)
            other = wire_price((Wire(((0, 0), (2, 2)), 8),), precision=precision)
            self.assertEqual(bound, other)
            self.assertEqual(bound.upper-bound.lower, 6)
        self.assertEqual(shared_price((SharedLabel(((12, 16),), 32768),)).upper, 0)
        self.assertEqual(shared_price((SharedLabel(line, 1),)).upper, 0)
        self.assertEqual(wire_price((Wire(((3, 3), (3, 3)), 16),)).upper, 0)

    def test_same_positions_and_interior(self):
        corners = ((0, 0), (4, 0), (4, 4), (0, 4))
        shared = shared_price((SharedLabel(corners),))
        interior = shared_price((SharedLabel(corners+((2, 2),)),))
        separate = wire_price(tuple(Wire(edge) for edge in zip(corners, corners[1:]+corners[:1], strict=True)))
        self.assertEqual(shared.lower, 8*shared.denominator)
        self.assertEqual(shared, interior)
        self.assertEqual(separate.lower, 16*separate.denominator)
        doubled = shared_price((SharedLabel(corners), SharedLabel(corners)))
        self.assertEqual(doubled, separate)
        # Equal resource price is inconclusive even for a disconnected graph.
        graph = (Wire((corners[0], corners[1])), Wire((corners[2], corners[3])))
        self.assertFalse(connects_target(corners, graph))
        self.assertIsNone(reject_restriction((SharedLabel(corners),), graph))

    def test_against_independent_supporting_edges(self):
        rng = Random(6719)
        with localcontext() as ctx:
            ctx.prec = 110
            for length in range(1, 12):
                for _ in range(14):
                    points = tuple((rng.randrange(-10, 11), rng.randrange(-10, 11)) for _ in range(length))
                    bound = shared_price((SharedLabel(points, 4),), precision=64)
                    reference = supporting_perimeter(points)
                    self.assertLessEqual(Decimal(bound.lower)/bound.denominator, reference)
                    self.assertGreaterEqual(Decimal(bound.upper)/bound.denominator, reference)

    def test_certificate_tamper_and_unsupported_inputs(self):
        target = (SharedLabel(((0, 0), (3, 0), (0, 4))),)
        with self.assertRaises(ValueError):
            reject_restriction(target, (Wire(((0, 0), (1, 0)), 3),))
        with self.assertRaises(ValueError):
            reject_restriction((SharedLabel(((0, 0), (.5, 2))),), ())
        with self.assertRaises(ValueError):
            reject_restriction((SharedLabel(()),), ())
        with self.assertRaises(ValueError):
            reject_restriction(target, (SharedLabel(((0, 0), (1, 0))),))
        resource = (Wire(((0, 0), (3, 0))),)
        proof = reject_restriction(target, resource)
        self.assertIsNotNone(proof)
        self.assertTrue(verify_rejection(target, resource, proof))
        self.assertFalse(verify_rejection(target, resource, replace(proof, target=replace(proof.target, lower=0))))

    def test_low_precision_never_fakes_strict_order(self):
        target = (SharedLabel(((0, 0), (1, 1))),)
        resource = (Wire(((0, 0), (1, 0))),)
        self.assertIsNone(reject_restriction(target, resource, precision=0))
        proof = reject_restriction(target, resource, precision=12)
        self.assertTrue(verify_rejection(target, resource, proof))

    def test_independent_tensor_contraction(self):
        sites = ((0, 0), (4, 0), (4, 4), (0, 4))
        center = (2, 2)
        graph = tuple(Wire((point, center)) for point in sites)
        self.assertTrue(connects_target(sites, graph))
        self.assertEqual(brute_copy_tree(sites, graph), {(0, 0, 0, 0): 1, (1, 1, 1, 1): 1})
        self.assertIsNone(reject_restriction((SharedLabel(sites),), graph))

    def test_search(self):
        counts = search()
        self.assertEqual(len(counts), 3)
        for result in counts.values():
            self.assertGreater(result["price_rejected"], 0)
            self.assertGreater(result["oracle_feasible"], 0)
            self.assertGreater(result["inconclusive_impossible"], 0)


if __name__ == "__main__":
    import sys
    if "--write" in sys.argv or "--reload" in sys.argv:
        document = json.dumps(build_receipt(), indent=2)+"\n"
        if "--write" in sys.argv:
            sys.argv.remove("--write")
            OUT.write_text(document, encoding="utf-8", newline="\n")
        else:
            sys.argv.remove("--reload")
            assert document == OUT.read_text(encoding="utf-8")
    unittest.main()
