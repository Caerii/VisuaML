import unittest
from dataclasses import replace

from evaluate_p_policy import bm25, governing, ref_chain, resolve, routed_context, score
from versioned_policy_cases import CONFIRMATION, DEVELOPMENT, suite


class VersionedPolicyTests(unittest.TestCase):
    def test_heldout_packets_are_disjoint_and_cover_both_workloads(self):
        self.assertTrue(set(CONFIRMATION).isdisjoint(DEVELOPMENT))
        work = suite(CONFIRMATION[:2], True)
        self.assertEqual({c.workload for c in work}, {"purchases", "handovers"})
        self.assertEqual(len(work), 14)

    def test_date_boundary_and_scope_resolve_against_revision(self):
        cases = suite(CONFIRMATION, True)
        for case in cases:
            if case.kind in ("historical", "boundary", "scoped", "conflict"):
                self.assertTrue(
                    score(resolve(case, governing(case)), case)["joint"], case.id
                )

    def test_compiler_abstains_on_missing_dependency(self):
        case = next(c for c in suite(CONFIRMATION, True) if c.kind == "missing")
        self.assertTrue(score(ref_chain(case, governing(case)), case)["joint"])

    def test_compiler_refuses_unrecognized_prose_merely_containing_an_id(self):
        case = next(c for c in suite(DEVELOPMENT, False) if c.kind == "delegated")
        anchor = governing(case)[0]
        rewritten = replace(anchor, text="Example from last year: " + anchor.text)
        self.assertIsNone(ref_chain(case, [rewritten]))

    def test_graph_compiler_leaves_implicit_references_for_model(self):
        case = next(c for c in suite(CONFIRMATION, True) if c.kind == "chain")
        self.assertIsNone(ref_chain(case, governing(case)))
        routed = {d.id for d in routed_context(case, governing(case))}
        self.assertTrue(set(case.sources) <= routed)
        self.assertEqual(len(bm25(case)), 8)


if __name__ == "__main__":
    unittest.main()
