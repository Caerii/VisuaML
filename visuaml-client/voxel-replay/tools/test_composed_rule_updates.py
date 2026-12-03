"""Regression checks for the interacting task and its protected edit."""

import unittest

import numpy as np
import torch

from bench_composed_rule_updates import CHAIN_GUARDS, DOSE, SLOTS, TARGETS, fixture, joint_edit, serve, trace
from train_hybrid_editable_memory import HybridMemory, episode
from visuaml.fast_weights.constraints import guarded_response_patch


class ComposedRuleTests(unittest.TestCase):
    def test_both_changes_are_needed_and_rollback_preserves_the_direct_branch(self):
        generator = torch.Generator().manual_seed(89633)
        for _ in range(32):
            item = episode(generator, SLOTS, .65, batch=1)
            old, new, routing = fixture(item, generator)
            expected = serve(new[0].tolist().__getitem__, routing)
            self.assertEqual(expected[0][0], 2)
            old_routes = serve(old[0].tolist().__getitem__, routing)
            self.assertEqual(old_routes[0][0], 1)
            self.assertEqual(old_routes[1], expected[1])
            for changed_slot in TARGETS:
                one = old.clone()
                one[0, changed_slot] = new[0, changed_slot]
                self.assertNotEqual(trace(one[0].tolist().__getitem__, routing)[-1], expected[0][-1])
            one = new.clone()
            one[0, 0] = old[0, 0]
            rolled_back = serve(one[0].tolist().__getitem__, routing)
            self.assertEqual(rolled_back[:2], old_routes[:2])
            self.assertEqual(rolled_back[2], expected[2])

    def test_guarded_joint_patch_preserves_source_guard_logits(self):
        generator = torch.Generator().manual_seed(2265)
        item = episode(generator, SLOTS, .65, batch=1)
        old, new, _ = fixture(item, generator)
        model = HybridMemory().eval()
        with torch.no_grad():
            source = model.prefill(item.keys, old, item.chart_a)
            patch, witness = joint_edit(source, new, CHAIN_GUARDS)
            before = model.logits(source)[0, list(CHAIN_GUARDS)]
            after = model.logits(source, patch[None])[0, list(CHAIN_GUARDS)]
        self.assertEqual(witness["response_rank"], 2)
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)
        self.assertGreater(float(patch.norm()), 0)
        self.assertLessEqual(float(patch.norm()), 2 * DOSE + 1e-6)

    def test_pair_solver_reports_infeasible_rank_and_radius_error(self):
        targets = np.array([[1., 1., 0.], [0., 0., 1.]])
        guards = np.array([[0., 1., 0.]])
        responses = np.array([[1.], [1.]])
        patch, witness = guarded_response_patch(targets, guards, responses, 2.)
        np.testing.assert_allclose(patch[:, 0], [1., 0., 1.], atol=1e-12)
        self.assertAlmostEqual(witness["response_error"], 0.)
        capped, witness = guarded_response_patch(targets, guards, responses, 1.)
        self.assertAlmostEqual(np.linalg.norm(capped), 1.)
        self.assertAlmostEqual(witness["guard_error"], 0.)
        self.assertGreater(witness["response_error"], 0.)
        unavailable, witness = guarded_response_patch(targets, targets[:1], responses, 2.)
        self.assertIsNone(unavailable)
        self.assertEqual(witness["response_rank"], 1)


if __name__ == "__main__":
    unittest.main()
