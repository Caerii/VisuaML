import unittest
from unittest.mock import patch

import torch

from qwen35_shared_boundary_cache import SharedMultiBoundaryPrefill
from test_qwen35_multiboundary_cache import FakeModel, FakeSnapshot


class SharedBoundaryTests(unittest.TestCase):
    def test_share_refreshed_cache_without_sharing_returned_cache(self):
        model = FakeModel()
        with patch('qwen35_multiboundary_cache.PartialPrefill', FakeSnapshot):
            multi = SharedMultiBoundaryPrefill(model, torch.ones(1, 2), (1, 2))
            _, boundary, returned = multi.rebuild()
            self.assertEqual(boundary, 2)
            self.assertIs(multi._snapshots[1]._cache, multi._snapshots[2]._cache)
            returned['value'] = 99
            self.assertEqual(multi._snapshots[1]._cache['value'], 1)
            with torch.no_grad():
                model.model.language_model.layers[1].weight.add_(1.)
            self.assertEqual(multi.rebuild()[:2], ('partial', 1))
            self.assertIs(multi._snapshots[1]._cache, multi._snapshots[2]._cache)
            self.assertEqual(multi.rebuild()[:2], ('partial', 2))


if __name__ == '__main__':
    unittest.main()
