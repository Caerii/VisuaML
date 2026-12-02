import unittest
from unittest.mock import Mock

from computational_motifs import BASE, identify, predictions
from evaluate_l_admission import panel
from evaluate_n_cold_reuse import admission
from motif_recurrence import MotifRecurrence
from motif_reuse_savings import ReuseSavings


class ReuseSavingsTests(unittest.TestCase):
    def test_needs_observed_search_and_enough_successful_reuse(self):
        timing = ReuseSavings()
        self.assertIsNone(timing.estimate("conditional_sum"))
        timing.observe("conditional_sum", 0.100, searched=True, qualified=False)
        for t in (0.020, 0.030):
            timing.observe(None, t, searched=False, qualified=True)
        timing.observe(None, 0.001, searched=False, qualified=False)
        self.assertIsNone(timing.estimate("conditional_sum"))
        timing.observe(None, 0.040, searched=False, qualified=True)
        self.assertAlmostEqual(timing.estimate("conditional_sum"), 0.065)
        self.assertIsNone(timing.estimate("recent_max"))

    def test_no_purchase_from_the_first_nomination(self):
        catalogue = dict(BASE)
        dev = panel("conditional_sum", 77291, 160, 9, "fresh")
        vote = identify(predictions(catalogue, dev[0]), dev[1])
        timing = ReuseSavings()
        recurrence = MotifRecurrence()
        confirmation = Mock(
            side_effect=lambda n: panel("conditional_sum", 77293, n, 10, "fresh")
        )
        first = admission(
            recurrence, timing, catalogue, vote, dev, confirmation, 24, 0.001
        )
        self.assertEqual(first["labels"], 0)
        confirmation.assert_not_called()
        recurrence.observe(first["proposal"])
        timing.observe(first["proposal"], 0.100, searched=True, qualified=False)
        for _ in range(3):
            recurrence.observe(None)
            timing.observe(None, 0.030, searched=False, qualified=True)
        next_ = admission(
            recurrence, timing, catalogue, vote, dev, confirmation, 24, 0.001
        )
        confirmation.assert_called_once_with(24)
        self.assertEqual(next_["admitted"], "conditional_sum")
        self.assertIn("conditional_sum", catalogue)

    def test_does_not_buy_when_reuse_costs_more(self):
        timing = ReuseSavings()
        recurrence = MotifRecurrence()
        catalogue = dict(BASE)
        timing.observe("conditional_sum", 0.040, searched=True, qualified=False)
        recurrence.observe("conditional_sum")
        for _ in range(3):
            timing.observe(None, 0.050, searched=False, qualified=True)
        dev = panel("conditional_sum", 77291, 160, 9, "fresh")
        vote = identify(predictions(catalogue, dev[0]), dev[1])
        confirmation = Mock(side_effect=AssertionError("unprofitable purchase"))
        receipt = admission(
            recurrence, timing, catalogue, vote, dev, confirmation, 24, 0.001
        )
        self.assertEqual(receipt["saving"], 0.0)
        self.assertEqual(receipt["reason"], "not_worth_buying")
        confirmation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
