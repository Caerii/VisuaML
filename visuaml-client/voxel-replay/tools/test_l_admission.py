import unittest
from unittest.mock import Mock

from audit_l_admission import crossing
from computational_motifs import BASE
from evaluate_l_admission import ADMISSION, admit, panel, purchase


class AdmissionTests(unittest.TestCase):
    def test_known_or_unsupported_task_does_not_buy_labels(self):
        purchase_panel = Mock(side_effect=AssertionError("unnecessary labels"))
        for rule, status in (("first", "matched"), ("unknown", "unexplained")):
            dev = panel(rule, 771041, 96, 8, "fresh")
            r = admit(
                "growing", dict(BASE), status, dev, purchase_panel, 10, 0.05, 0.001
            )
            self.assertEqual(r["labels"], 0)
        purchase_panel.assert_not_called()

    def test_expensive_and_late_purchase(self):
        self.assertTrue(purchase(0.06, 12, 0.001))
        self.assertFalse(purchase(0.06, 12, 0.01))
        self.assertFalse(purchase(0.06, 0, 0.0))

    def test_requires_an_independent_confirmation(self):
        dev = panel("conditional_sum", 77291, 160, 9, "fresh")
        independent = Mock(
            side_effect=lambda n: panel("conditional_sum", 77293, n, 10, "fresh")
        )
        catalogue = dict(BASE)
        result = admit(
            "growing", catalogue, "unexplained", dev, independent, 20, 0.06, 0.001
        )
        independent.assert_called_once_with(ADMISSION)
        self.assertEqual(result["admitted"], "conditional_sum")
        self.assertIn("conditional_sum", catalogue)
        conflict = Mock(side_effect=lambda n: panel("unknown", 77293, n, 10, "fresh"))
        catalogue = dict(BASE)
        result = admit(
            "growing", catalogue, "unexplained", dev, conflict, 20, 0.06, 0.001
        )
        self.assertIsNone(result["admitted"])
        self.assertNotIn("conditional_sum", catalogue)

    def test_break_even_excludes_transient_or_lower_quality_wins(self):
        a = [
            {"cost_difference": -1.0, "quality_difference": -0.02},
            {"cost_difference": -1.0, "quality_difference": 0.0},
            {"cost_difference": 1.0, "quality_difference": 0.0},
            {"cost_difference": -1.0, "quality_difference": 0.0},
        ]
        self.assertEqual(crossing(a, 0.01), 4)


if __name__ == "__main__":
    unittest.main()
