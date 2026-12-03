"""Check signed boundary soundness and minimality against exhaustive controls."""

import unittest

from visuaml.fast_weights.boolean_rule import compile_boolean_mask, compile_infix_mask, compile_logic_aliases
from visuaml.fast_weights.monotone_audit import compose_boundaries, conjunction_boundary, monotone_boundary


class MonotoneAuditTests(unittest.TestCase):
    def test_composition_matches_every_three_input_monotone_function_pair(self):
        for negative in range(8):
            functions = []
            for mask in range(256):
                try:
                    functions.append((mask, monotone_boundary(mask, 3, negative)))
                except ValueError:
                    continue
            for left_mask, left in functions:
                for right_mask, right in functions:
                    for operation, expected in (("and", left_mask & right_mask),
                                                ("or", left_mask | right_mask)):
                        self.assertEqual(compose_boundaries(left, right, 3, operation, negative),
                                         monotone_boundary(expected, 3, negative))

    def test_overlapping_large_rules(self):
        width = 100
        first = conjunction_boundary(width, (1 << 50) - 1)
        second = conjunction_boundary(width, ((1 << 50) - 1) << 25)
        both = compose_boundaries(first, second, width, "and")
        either = compose_boundaries(first, second, width, "or")
        self.assertEqual(len(both.minimal_true), 1)
        self.assertEqual(len(both.maximal_false), 75)
        self.assertEqual(len(either.minimal_true), 2)
        self.assertEqual(len(either.maximal_false), 25 + 25 * 25)

    def test_symbolic_conjunction_matches_exhaustive_with_signed_irrelevant_inputs(self):
        for width in range(1, 6):
            size = 1 << width
            for required in range(size):
                mask = sum(1 << row for row in range(size) if row & required == required)
                for negative in range(size):
                    signed = sum(1 << (row ^ negative) for row in range(size) if mask & (1 << row))
                    self.assertEqual(conjunction_boundary(width, required, negative),
                                     monotone_boundary(signed, width, negative))

    def test_large_conjunction_boundary_has_one_row_per_required_input(self):
        boundary = conjunction_boundary(100, (1 << 100) - 1)
        self.assertEqual(len(boundary.minimal_true), 1)
        self.assertEqual(len(boundary.maximal_false), 100)

    def test_three_input_parser_agrees_with_generalized_parser(self):
        for text in ("n and not a", "exactly_one(n, a, d)", "(n ^ a) or not d"):
            with self.subTest(text=text):
                self.assertEqual(compile_infix_mask(text), compile_boolean_mask(text, ("n", "a", "d")))

    def test_all_signed_three_input_classes_match_independent_comparability_check(self):
        for directions in range(8):
            monotone = []
            for mask in range(256):
                # Check every comparable pair rather than just adjacent vertices.
                truth = [bool(mask & (1 << (row ^ directions))) for row in range(8)]
                increasing = all(not truth[a] or truth[b]
                                 for a in range(8) for b in range(8) if a & b == a)
                if increasing:
                    monotone.append((mask, monotone_boundary(mask, 3, directions)))
                else:
                    with self.assertRaises(ValueError):
                        monotone_boundary(mask, 3, directions)
            self.assertEqual(len(monotone), 20)
            for first, boundary in monotone:
                for second, _ in monotone:
                    same_on_boundary = all(not ((first ^ second) & (1 << row)) for row in boundary.rows)
                    self.assertEqual(same_on_boundary, first == second)
                for row in boundary.rows:
                    monotone_boundary(first ^ (1 << row), 3, directions)

    def test_six_input_polarity_and_counterexample(self):
        letters = tuple("abcdef")
        mask = compile_boolean_mask("(a or b) and (c or d) and (e or not f)", letters)
        boundary = monotone_boundary(mask, 6, 1 << 5)
        self.assertLess(len(boundary.rows), 64)
        with self.assertRaises(ValueError):
            monotone_boundary(mask, 6)
        for row in range(64):
            hidden = mask ^ (1 << row)
            if row in boundary.rows:
                continue
            with self.assertRaises(ValueError):
                monotone_boundary(hidden, 6, 1 << 5)

    def test_equivalent_notations_preserve_operator_precedence(self):
        letters = tuple("abc")
        expected = compile_boolean_mask("not a and b or c", letters)
        self.assertEqual(compile_logic_aliases("!a && b || c", letters), expected)
        self.assertEqual(compile_logic_aliases("NOT a AND b OR c", letters), expected)
        self.assertEqual(compile_logic_aliases("!(a AND (b || c))", letters),
                         compile_boolean_mask("not (a and (b or c))", letters))
        for invalid in ("!a ^ b", "a != b", "a == true", "a OR b}", "x && a"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compile_logic_aliases(invalid, letters)

    def test_reference_boundary_growth_for_conjunction_and_majority(self):
        from math import comb

        for width in (3, 6, 9, 12):
            rows = 1 << width
            conjunction = 1 << (rows - 1)
            threshold = width // 2 + 1
            majority = sum(1 << row for row in range(rows) if row.bit_count() >= threshold)
            self.assertEqual(len(monotone_boundary(conjunction, width).rows), width + 1)
            self.assertEqual(len(monotone_boundary(majority, width).rows),
                             comb(width, threshold) + comb(width, threshold - 1))


if __name__ == "__main__":
    unittest.main()
