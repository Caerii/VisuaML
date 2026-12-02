import unittest

import numpy as np

from computational_motifs import (
    BASE,
    COMPOSITIONS,
    EventBatch,
    Motif,
    diagnostic_order,
    identify,
    predictions,
)


class MotifLibraryTests(unittest.TestCase):
    def setUp(self):
        self.batch = EventBatch(
            np.asarray([[[0, 3, 1], [1, 7, 1], [0, 4, 0], [0, 2, 1]]]),
            np.asarray([[0, 1]]),
        )

    def test_ordered_reductions_and_composition(self):
        expected = {
            "first": 3,
            "last": 2,
            "sum": 1,
            "count": 3,
            "min": 2,
            "max": 4,
            "stack": 4,
            "queue": 4,
            "conditional_last": 2,
            "recent_last": 2,
            "related_first": 7,
            "conditional_sum": 5,
        }
        all_outputs = predictions({**BASE, **COMPOSITIONS}, self.batch)
        for name, answer in expected.items():
            self.assertEqual(int(all_outputs[name][0]), answer, name)
        first_access = EventBatch(self.batch.events, np.asarray([[0, 0]]))
        self.assertEqual(int(BASE["stack"].apply(first_access)[0]), 2)
        self.assertEqual(int(BASE["queue"].apply(first_access)[0]), 3)

    def test_ambiguity_and_unknown_have_distinct_results(self):
        panel = {"a": np.array([1, 2]), "b": np.array([1, 3])}
        self.assertEqual(identify(panel, np.array([1, 2])).motif, "a")
        self.assertEqual(identify(panel, np.array([7, 7])).status, "unexplained")
        self.assertEqual(
            identify({k: v[:1] for k, v in panel.items()}, np.array([1])).status,
            "ambiguous",
        )
        self.assertEqual(identify({}, np.array([1])).status, "empty")

    def test_active_order_exposes_disagreement_first(self):
        panel = {"a": np.array([1, 1, 2]), "b": np.array([1, 2, 2])}
        self.assertEqual(diagnostic_order(panel, 3, 3).tolist()[0], 1)
        self.assertEqual(len(set(diagnostic_order(panel, 3, 3))), 3)

    def test_reject_bad_operator_and_probe_shapes(self):
        with self.assertRaises(ValueError):
            Motif("bad", "BOGUS")
        with self.assertRaises(ValueError):
            Motif("bad-window", "first", window=0)
        with self.assertRaises(ValueError):
            identify({"first": np.asarray([1])}, np.asarray([1, 2]))

    def test_reject_mismatched_batch_shape(self):
        with self.assertRaises(ValueError):
            EventBatch(self.batch.events, np.asarray([[0, 1], [1, 1]]))


if __name__ == "__main__":
    unittest.main()
