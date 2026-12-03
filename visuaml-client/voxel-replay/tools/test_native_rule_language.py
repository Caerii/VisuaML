"""Check version controls and answer polarity before running local models."""

from collections import Counter
import unittest

from bench_language_rule_controls import balanced_cases, corpus
from bench_native_rule_language import KEYS, cases, resolve


class RuleLanguageTests(unittest.TestCase):
    def test_both_versions_have_balanced_labels_and_balanced_switches(self):
        for _, old, current, _ in corpus():
            decisions = list(balanced_cases(old, current))
            for attr in ("expected", "old_expected"):
                self.assertEqual(Counter(getattr(item, attr) for item in decisions), {"A": 4, "B": 4})
            switches = [item for item in decisions if item.expected != item.old_expected]
            self.assertEqual(Counter(item.expected for item in switches), {"A": 2, "B": 2})
            for item in decisions:
                self.assertEqual(resolve(item, *(current[key] for key in KEYS)), item.expected)
                self.assertEqual(resolve(item, *(old[key] for key in KEYS)), item.old_expected)
                verb = "release" if item.mode == "both" else "today"
                self.assertIn(f"{item.positive_label} for {verb}", item.prompt)

    def test_native_switch_subset_is_balanced_before_and_after(self):
        for _, old, current, _ in corpus():
            switches = [item for item in cases(old, current) if item.expected != item.old_expected]
            self.assertEqual(Counter(item.expected for item in switches), {"A": 2, "B": 2})
            self.assertEqual(Counter(item.old_expected for item in switches), {"A": 2, "B": 2})

    def test_full_log_includes_pending_values_and_extraction_returns_only_current(self):
        for _, old, current, logs in corpus():
            self.assertEqual(len(logs["full_log"]), 6)
            self.assertEqual(sum("pending approval" in line for line in logs["full_log"]), 2)
            for key in KEYS:
                self.assertIn(f"{key.title()}, approved revision 1: {old[key]}.", logs["stale_only"])
                self.assertIn(f"{key.title()}, approved revision 2: {current[key]}.", logs["latest_only"])


if __name__ == "__main__":
    unittest.main()
