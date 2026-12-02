import unittest
from unittest.mock import Mock

from adaptive_motif_memory import AdaptiveMotifMemory, pays_for_confirmation
from computational_motifs import identify, predictions
from evaluate_l_admission import panel
from evaluate_o_shifts import adaptive_admission, charge_at_quote
from motif_reuse_savings import ReuseSavings


class AdaptiveMemoryTests(unittest.TestCase):
    def test_forecast_expires_after_a_drought(self):
        memory = AdaptiveMotifMemory()
        memory.observe("conditional_sum", 1)
        memory.observe("conditional_sum", 3)
        self.assertGreater(memory.forecast("conditional_sum", 4, 40), 0)
        for step in range(4, 14):
            memory.observe(None, step)
        self.assertEqual(memory.forecast("conditional_sum", 14, 40), 0)
        memory.observe("conditional_sum", 14)
        self.assertGreater(memory.forecast("conditional_sum", 15, 40), 0)

    def test_reactivate_without_purchased_labels(self):
        rule = "conditional_sum"
        memory = AdaptiveMotifMemory()
        memory.observe(rule, 1)
        memory.activate(rule)
        self.assertEqual(memory.sleep(11), (rule,))
        dev = panel(rule, 77291, 160, 9, "fresh")
        vote = identify(predictions(memory.catalogue(), dev[0]), dev[1])
        self.assertEqual(memory.check_dormant(dev, vote), rule)
        self.assertIn(rule, memory.catalogue())
        self.assertNotIn(rule, memory.dormant)

    def test_dormant_motif_requires_matching_intent(self):
        rule = "conditional_sum"
        memory = AdaptiveMotifMemory()
        memory.observe(rule, 1)
        memory.activate(rule)
        memory.sleep(11)
        x, _ = panel(rule, 77291, 160, 9, "fresh")
        _, y = panel("unknown", 77291, 160, 9, "fresh")
        vote = identify(predictions(memory.catalogue(), x), y)
        self.assertIsNone(memory.check_dormant((x, y), vote))
        self.assertIn(rule, memory.dormant)

    def test_dormant_candidate_must_survive_the_second_slice(self):
        rule = "conditional_sum"
        memory = AdaptiveMotifMemory()
        memory.observe(rule, 1)
        memory.activate(rule)
        memory.sleep(11)
        x, y = panel(rule, 77291, 160, 9, "fresh")
        _, contradicted = panel("unknown", 77291, 160, 9, "fresh")
        y[80:] = contradicted[80:]
        vote = identify(predictions(memory.catalogue(), x), y)
        self.assertIsNone(memory.check_dormant((x, y), vote))
        self.assertIn(rule, memory.dormant)

    def test_higher_quote_does_not_call_label_provider(self):
        rule = "conditional_sum"
        memory = AdaptiveMotifMemory()
        timing = ReuseSavings()
        for n in range(1, 4):
            memory.observe(rule, n)
            timing.observe(rule, 0.090, searched=True, qualified=False)
            timing.observe(None, 0.030, searched=False, qualified=True)
        bank = memory.catalogue()
        dev = panel(rule, 77291, 160, 9, "fresh")
        vote = identify(predictions(bank, dev[0]), dev[1])
        forbidden = Mock(side_effect=AssertionError("expensive labels"))
        result = adaptive_admission(
            memory, timing, bank, vote, dev, forbidden, 4, 30, 0.012
        )
        self.assertEqual(result["reason"], "quote_too_high")
        self.assertEqual(result["labels"], 0)
        forbidden.assert_not_called()
        self.assertTrue(
            pays_for_confirmation(result["forecast"], result["saving"], 0.001, 24)
        )

    def test_invalid_quote_fails_before_acquisition(self):
        with self.assertRaises(ValueError):
            pays_for_confirmation(1.0, 0.05, float("nan"), 24)

    def test_invoice_uses_the_quote_at_purchase(self):
        row = {"quote": 0.008, "admission": {"seconds": 0.005, "labels": 24}}
        self.assertAlmostEqual(charge_at_quote(row)["admission"]["seconds"], 0.197)
        self.assertEqual(row["admission"]["seconds"], 0.005)


if __name__ == "__main__":
    unittest.main()
