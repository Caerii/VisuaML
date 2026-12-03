"""Position alignment, bit-preserving round trips, and registry identity."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from qwen_attention_code_edit import Site
from qwen_portable_cache_address import Registry, restore_arrays, rotate_records, snapshot_arrays
from visuaml.fast_weights.snapshots import StaleSnapshotError


class PortableCacheTests(unittest.TestCase):
    def test_rotary_rebase_composes_and_preserves_values(self):
        records = (Site(0, 0, "first", ("keys",)), Site(0, 0, "first", ("values",)))
        data = np.asarray([[1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.]], dtype=np.float32)
        freqs = np.array([.2, .07])
        moved = rotate_records(data, records, freqs, 6)
        recovered = rotate_records(moved, records, freqs, -6)
        combined = rotate_records(rotate_records(data, records, freqs, 4), records, freqs, 2)
        np.testing.assert_allclose(combined, moved, atol=1e-6)
        np.testing.assert_allclose(recovered, data, atol=1e-6)
        np.testing.assert_array_equal(moved[1], data[1])
        self.assertEqual(moved[0, -1], data[0, -1])

    def test_snapshot_preserves_bits_and_rejects_wrong_key(self):
        original = torch.tensor([.7, -2.75, 9.], dtype=torch.bfloat16).reshape(1, 1, 1, 3)
        cache = SimpleNamespace(layers=[SimpleNamespace(keys=original)])
        blank = SimpleNamespace(layers=[SimpleNamespace(keys=torch.zeros_like(original))])
        arrays = snapshot_arrays(cache)
        self.assertEqual(arrays["l0.keys"].dtype, np.dtype("int16"))
        self.assertTrue(torch.equal(restore_arrays(blank, arrays).layers[0].keys, original))
        with TemporaryDirectory() as folder:
            registry = Registry("checkpoint", "tokenizer", Path(folder))
            registry.put("scope-one", 1, cache, 1)
            payload, length = registry.get("scope-one", 1)
            self.assertEqual(length, 1)
            np.testing.assert_array_equal(payload["l0.keys"], arrays["l0.keys"])
            registry.entries["scope-two", 1] = registry.entries["scope-one", 1]
            with self.assertRaises(StaleSnapshotError):
                registry.get("scope-two", 1)


if __name__ == "__main__":
    unittest.main()
