"""Check parser agreement, version substitution and finite-audit coverage."""

import unittest

from bench_compile_written_rules import advances, audit, read_records, values_at
from visuaml.fast_weights.boolean_rule import BooleanRule, compile_infix_mask, compile_mask
from visuaml.fast_weights.version_index import SnapshotStore


class BooleanRuleTests(unittest.TestCase):
    def test_infix_and_postfix_agree_for_all_valuations(self):
        notebook, archive, dispatch = "oak", "ash", "elm"
        cases = (
            ("n a d or and", "n and (a or d)", lambda n, a, d: n and (a or d)),
            ("n a and d or", "(n and a) or d", lambda n, a, d: (n and a) or d),
            ("n a or d not and", "(n or a) and not d", lambda n, a, d: (n or a) and not d),
            ("n a d one", "exactly_one(n, a, d)", lambda n, a, d: int(n) + int(a) + int(d) == 1),
            ("n a xor d and", "(n ^ a) and d", lambda n, a, d: (n != a) and d),
        )
        for postfix, infix, expected in cases:
            with self.subTest(postfix=postfix):
                mask = compile_mask(postfix)
                self.assertEqual(mask, compile_infix_mask(infix))
                program = BooleanRule((notebook, archive, dispatch), mask, "B")
                for row in range(8):
                    checks = tuple(bool(row & (1 << i)) for i in range(3))
                    values = values_at(program.codes, ("x", "y", "z"), row)
                    self.assertEqual(program.decide(values), "B" if expected(*checks) else "A")

    def test_invalid_syntax_cannot_become_an_executable_rule(self):
        for expression in ("n a", "n and", "n a d or", "bad"):
            with self.subTest(postfix=expression), self.assertRaises(ValueError):
                compile_mask(expression)
        for expression in ("n + a", "n and unknown", "exactly_one(n, a)",
                           "n in a", "n[0]", "other(n)", "n or True"):
            with self.subTest(infix=expression), self.assertRaises(ValueError):
                compile_infix_mask(expression)

    def test_partial_audits_accept_wrong_total_functions(self):
        literals, wrong = ("oak", "ash", "elm"), ("x", "y", "z")
        expected = compile_mask("n a d or and")
        false_accepts = {name: 0 for name in ("one_row", "four_rows", "exhaustive")}
        for mask in range(256):
            if mask == expected:
                continue
            program = BooleanRule(literals, mask, "A")
            audits = audit(program, literals, wrong, lambda n, a, d: n and (a or d), "A")
            for name, result in audits.items():
                false_accepts[name] += result["passed"]
        self.assertEqual(false_accepts, {"one_row": 127, "four_rows": 15, "exhaustive": 0})

    def test_current_and_historical_reads_use_the_requested_version(self):
        store = SnapshotStore()
        codes, wrong = ("oak", "ash", "elm"), ("x", "y", "z")
        program = BooleanRule(codes, compile_mask("n d and"), "A")
        first = advances(store, values_at(codes, wrong, 5))
        latest = advances(store, values_at(codes, wrong, 1))
        self.assertEqual(program.decide(read_records(store, latest)), "B")
        self.assertEqual(program.decide(read_records(store, first)), "A")


if __name__ == "__main__":
    unittest.main()
