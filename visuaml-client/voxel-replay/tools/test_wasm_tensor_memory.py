"""Verify WASM plan admission and its bounded tensor host protocol."""

from unittest import TestCase, main

import torch
import wasmtime

from replay_wasm_semantic_admission import cited_operation
from train_hybrid_editable_memory import HybridMemory, episode
from wasm_tensor_memory import HAND, LEARNED_HAND, Transaction, compile_plan, execute


class WasmTensorMemoryTests(TestCase):
    def test_compiler_requires_a_complete_bounded_plan(self):
        engine = wasmtime.Engine()
        for plan in (("try_small",), (*HAND, "try_small"), (*HAND, "arbitrary_write"), (*HAND, {})):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                compile_plan(engine, plan)

    def test_guest_matches_hand_protocol_on_same_real_tensors(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        model = HybridMemory().eval()
        net = type("FixedDose", (), {"predict": lambda self, x: 1})()
        data = episode(torch.Generator().manual_seed(120), 9, .8, batch=1)
        engine = wasmtime.Engine()
        module, _ = compile_plan(engine, LEARNED_HAND)
        first = Transaction(model, net, data, 1)
        second = Transaction(model, net, data, 1)
        self.assertEqual(execute(engine, module, LEARNED_HAND, first), execute(engine, None, LEARNED_HAND, second))
        self.assertEqual(first.attempts, second.attempts)
        self.assertLessEqual(len(first.attempts), 3)
        with self.assertRaises(ValueError):
            first.commit()

    def test_explicit_revision_and_field_are_required(self):
        self.assertEqual(cited_operation("Use red pin for valve log if revision 1 is the latest."), ("write", 0, 1, 0))
        self.assertEqual(cited_operation("Take the pressure card out of service at revision 2."), ("retire", 2, 2, None))
        with self.assertRaises(ValueError):
            cited_operation("Use red pin for valve log.")
        with self.assertRaises(ValueError):
            cited_operation("Read the valve log or pressure card.")


if __name__ == "__main__":
    main()
