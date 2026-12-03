import unittest

from summarize_qwen_transfer_gate import replay, summarize_policies


class TransferGateCostTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "audit": {"own": {"exact": True, "seconds": 3.}, "direct": {"exact": False, "seconds": 2.}},
            "choices": {"own_first": "own", "direct_first": "direct", "geometry_first": "own",
                        "response_first": "direct"},
            "costs": {"own_setup": 1., "source_setup": 4., "response": .5, "geometry": .1},
        }

    def test_fallback_and_prepaid_diagnostic_costs(self):
        self.assertEqual(replay(self.row, "own_first"), {"exact": True, "seconds": 4., "tried": ["own"]})
        self.assertEqual(replay(self.row, "direct_first")["seconds"], 10.)
        self.assertAlmostEqual(replay(self.row, "geometry_first")["seconds"], 8.1)
        self.assertEqual(replay(self.row, "response_first")["seconds"], 10.5)
        self.assertEqual(replay(self.row, "response_first", source_warm=True)["seconds"], 6.5)

    def test_per_case_oracle_has_more_headroom_than_fixed_orders(self):
        second = dict(self.row, audit={
            "own": {"exact": False, "seconds": 3.}, "direct": {"exact": True, "seconds": 2.}
        })
        summary = summarize_policies([self.row, second], source_warm=False)
        self.assertEqual(summary["perfect_order_seconds"], 11.)
        self.assertEqual(summary["best_fixed_order_headroom"], 3.)


if __name__ == "__main__":
    unittest.main()
