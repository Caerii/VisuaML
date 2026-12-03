"""Check the planner's objective and the label-only audit interface."""

from itertools import permutations
import unittest

from visuaml.fast_weights.boolean_rule import compile_infix_mask
from visuaml.fast_weights.rule_audit import MASK_COUNT, counterfactual_errors, optimal_audit, run_audit


class RuleAuditTests(unittest.TestCase):
    def test_optimal_order_matches_brute_force(self):
        weights = [int(i % 3 == 0) + i % 5 for i in range(MASK_COUNT)]

        def objective(order):
            missed, labels = 0, 0
            for error, weight in enumerate(weights):
                spent, witness = run_audit(order, lambda row: bool(error & (1 << row)))
                labels += spent * weight
                missed += weight if error and witness is None else 0
            return missed, labels, order

        for budget in (0, 1, 2, 3):
            best = min(objective(order) for order in permutations(range(8), budget))
            plan = optimal_audit(weights, budget)
            self.assertEqual((plan.undetected_weight, plan.label_weight, plan.order), best)

    def test_uniform_prior_cannot_prefer_one_row(self):
        for budget in range(9):
            plan = optimal_audit([1] * MASK_COUNT, budget)
            self.assertEqual(plan.order, tuple(range(budget)))
            self.assertEqual(plan.undetected_weight, (1 << (8 - budget)) - 1)

    def test_audit_reads_only_planned_labels_until_the_first_disagreement(self):
        calls = []

        def disagrees(row):
            calls.append(row)
            return row == 3

        self.assertEqual(run_audit((0, 3, 2, 5), disagrees), (2, 3))
        self.assertEqual(calls, [0, 3])
        self.assertEqual(run_audit((1, 2), disagrees), (2, None))

    def test_counterfactuals_include_lost_a_branch_and_swapped_roles(self):
        strictly_notebook = 0xAA
        errors = counterfactual_errors(strictly_notebook)
        self.assertIn(strictly_notebook, errors)
        self.assertIn(strictly_notebook ^ 0xCC, errors)
        self.assertIn(0xFF, errors)
        self.assertEqual(counterfactual_errors(0), set())

    def test_all_error_alternatives_can_be_expressed_in_the_actual_rule_language(self):
        minterms = ["(" + " and ".join(name if row & (1 << i) else "not " + name
                                      for i, name in enumerate(("n", "a", "d"))) + ")"
                    for row in range(8)]
        for mask in range(MASK_COUNT):
            expression = " or ".join(term for row, term in enumerate(minterms) if mask & (1 << row))
            self.assertEqual(compile_infix_mask(expression or "n and not n"), mask)


if __name__ == "__main__":
    unittest.main()
