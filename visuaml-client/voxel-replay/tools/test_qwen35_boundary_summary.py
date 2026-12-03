from itertools import combinations
import unittest

from summarize_qwen35_boundary_bands import summarize


def arm(attention, identity, bands, target, foil):
    reads = {"target": {"logits": [0., target, foil, 0.], "exact": True, "tokens": [8, 9]},
             "archive": {"exact": True, "tokens": [6, 7]}}
    return {"attention": attention, "identity": identity, "bands": bands, "reads": reads, "warm": reads}


class BoundarySummaryTest(unittest.TestCase):
    def test_pairwise_prediction_leaves_only_three_way_term(self):
        bands = ("early", "middle", "late")
        factorial = []
        for attention in (False, True):
            for size in range(4):
                target = size + 2 * (size * (size - 1) // 2) + 5 * (size == 3)
                for group in combinations(bands, size):
                    factorial.append(arm(attention, "new", group, target, 0.))
        for group in [(band,) for band in bands] + [bands]:
            factorial.append(arm(True, "foil", group, 0., 1.))
        row = {"conditions": factorial, "audit_qualified": False, "foil_qualified": True,
               "recurrent_norms": {band: [1., 1.] for band in bands},
               "answer_ids": {"foil": [8, 9]}, "seconds": {"serial": 4., "warm": 1.}}
        receipt = {"checkpoint": "synthetic", "recurrent_bands": bands, "results": [row]}
        report = summarize(receipt)
        self.assertEqual(report["interactions"]["half_attention"],
                         {"mean_abs_additive_error": 11., "mean_abs_pairwise_error": 5.})
        self.assertEqual(report["foil"]["early"]["two_way_shift"], 1)
        self.assertEqual(report["foil"]["early"]["median_identity_contrast"], 2.)
        self.assertEqual(report["warm_token_differences"], 0)
