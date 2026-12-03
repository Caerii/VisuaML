"""Regression checks for matched component interventions and semantic effects."""

from dataclasses import replace
from hashlib import sha256
import json
import unittest

import numpy as np

from qwen_key_value_factorial import factorial
from qwen_memory_object import MemoryObject, Request, authorized_patch
from qwen_typed_attention_transfer import Target


class MemoryFactorialTests(unittest.TestCase):
    def test_key_and_value_doses_are_matched_separately(self):
        stored = np.asarray([[2., 0.], [0., 3.]], dtype=np.float32)
        recomputed = np.asarray([[0., 5.], [7., 0.]], dtype=np.float32)
        masks = np.array([True, False]), np.array([False, True])
        candidates = factorial(stored, recomputed, masks)
        for values in candidates.values():
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), np.array([5., 7.]))
        np.testing.assert_array_equal(candidates["recomputed_key_stored_value"], [[0., 5.], [0., 7.]])
        np.testing.assert_array_equal(candidates["stored_key_recomputed_value"], [[5., 0.], [7., 0.]])

    def test_scope_and_write_effect_gate_the_same_payload(self):
        text = "Archive code: clay bowl.\nNotebook code: blank entry."
        tokens = (14, 16, 20, 21, 37)
        locations = ((11, 0, 2, "keys"), (11, 0, 3, "values"))
        case = ((text, text), (tokens, tokens), ((), (71, 72)), (), (),
                {"first": slice(2, 3), "second": slice(3, 4)})
        memory = MemoryObject("team", "notebook_code", 1, "model", "tokenizer", "footprint", (71, 72),
                              "answer", ((11, 0, "first", "keys"), (11, 0, "second", "values")),
                              2, "receipt", "sha256", 4.)
        request = Request("team", "notebook_code", 1, "model", "tokenizer", "footprint",
                          text, tokens, (20, 21), case)
        target = Target("model", sha256(json.dumps(list(tokens)).encode()).hexdigest(), 0, locations, 2, "torch.bfloat16")
        data = np.ones((2, 2), np.float32)
        self.assertEqual(len(authorized_patch(memory, request, target, data).values), 16)
        for bad, dest, offsets in ((replace(request, entity="other"), target, data),
                                   (replace(request, revision=2), target, data),
                                   (request, replace(target, records=locations[::-1]), data),
                                   (request, replace(target, revision=1), data),
                                   (request, target, data * 3)):
            with self.subTest(request=bad, target=dest), self.assertRaises(ValueError):
                authorized_patch(memory, bad, dest, offsets)


if __name__ == "__main__":
    unittest.main()
