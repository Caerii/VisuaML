import unittest
from unittest.mock import Mock

from computational_motifs import BASE, identify, predictions
from evaluate_l_admission import panel
from evaluate_m_recurrence import learn_admission
from motif_recurrence import MotifRecurrence


class RecurrenceTests(unittest.TestCase):
    def test_first_sighting_has_no_estimated_reuse(self):
        model = MotifRecurrence()
        self.assertEqual(model.expected_reuses("recent_max", 40), 0)
        model.observe("recent_max")
        self.assertGreater(model.expected_reuses("recent_max", 40), 0)
        self.assertEqual(model.expected_reuses("recent_sum", 40), 0)

    def test_elapsed_misses_and_shorter_horizon_lower_forecast(self):
        model = MotifRecurrence()
        for _ in range(4):
            model.observe("conditional_sum")
        prior = model.expected_reuses("conditional_sum", 12)
        for _ in range(12):
            model.observe(None)
        self.assertLess(model.expected_reuses("conditional_sum", 12), prior)
        self.assertLess(
            model.expected_reuses("conditional_sum", 4),
            model.expected_reuses("conditional_sum", 12),
        )
        self.assertEqual(model.expected_reuses("conditional_sum", 0), 0)

    def test_admission_uses_prior_nominations_and_verifies_independently(self):
        bank = dict(BASE)
        model = MotifRecurrence()
        dev = panel("conditional_sum", 77291, 160, 9, "fresh")
        vote = identify(predictions(bank, dev[0]), dev[1])
        confirmation = Mock(
            side_effect=lambda n: panel("conditional_sum", 77293, n, 10, "fresh")
        )
        first = learn_admission(model, bank, vote, dev, confirmation, 20, 0.06, 0.001)
        self.assertEqual(first["labels"], 0)
        confirmation.assert_not_called()
        second = learn_admission(model, bank, vote, dev, confirmation, 20, 0.06, 0.001)
        self.assertEqual(second["admitted"], "conditional_sum")
        confirmation.assert_called_once_with(24)
        self.assertIn("conditional_sum", bank)

    def test_isolated_proposals_do_not_purchase(self):
        bank = dict(BASE)
        model = MotifRecurrence()
        first = panel("conditional_sum", 77291, 160, 9, "fresh")
        second = panel("recent_max", 77301, 160, 9, "fresh")
        confirmation = Mock(side_effect=AssertionError("unexpected purchase"))
        for dev in (first, second):
            vote = identify(predictions(bank, dev[0]), dev[1])
            decision = learn_admission(
                model, bank, vote, dev, confirmation, 40, 0.06, 0.001
            )
            self.assertEqual(decision["labels"], 0)
        confirmation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
