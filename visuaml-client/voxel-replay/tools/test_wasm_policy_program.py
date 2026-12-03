"""Regression checks for the code-admission boundary and batched execution."""

import unittest

from bench_wasm_policy_runtime import MAX_RECORDS, BatchRanker
from wasm_policy_program import WasmRanker, encode, known_cases, lower, rank_reference


class ProgramAdmissionTests(unittest.TestCase):
    def test_lower_accepts_only_known_total_expressions(self):
        for malformed in ("(loop 1)", "(add start)", "(add start 1) 0", "other",
                          "(if (eq scope 2) 1)", "(i32.load 0)"):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                lower(malformed)
        with self.assertRaises(ValueError):
            encode("(i32.const 2147483648)")
        with self.assertRaises(ValueError):
            encode("(i32.const 0) (memory 1)")

    def test_batched_record_order_and_bounds(self):
        expression = lower("(if (eq scope 2) (add start boost) (add asof expiry))")
        wat = encode(expression)
        scalar, batch = WasmRanker(wat), BatchRanker(wat)
        rows = list(known_cases())[:MAX_RECORDS]
        self.assertEqual(batch(rows), tuple(scalar(*row) for row in rows))
        self.assertEqual(batch(()), ())
        with self.assertRaises(ValueError):
            batch(rows + rows[:1])
        with self.assertRaises(ValueError):
            batch([(1, 2, 3)])

    def test_reference_boundary_and_priority(self):
        self.assertEqual(rank_reference(20, 30, 19, 2, 1, 99), -1)
        self.assertEqual(rank_reference(20, 30, 20, 2, 1, 99), 119)
        self.assertEqual(rank_reference(20, 30, 29, 1, 1, 99), 20)
        self.assertEqual(rank_reference(20, 30, 30, 2, 1, 99), -1)


if __name__ == "__main__":
    unittest.main()
