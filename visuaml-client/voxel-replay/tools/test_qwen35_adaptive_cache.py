import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qwen35_adaptive_cache import AdaptivePartialPrefill


class FakeSnapshot:
    def __init__(self, state):
        self.state = state
        self._versions = (state['version'],)
        self._cache = {'version': state['version']}
        self.activation_bytes = 12

    def _signature(self):
        return (self.state['version'],)

    def rebuild(self):
        return {'partial': self.state['version']}


class AdaptiveCacheTests(unittest.TestCase):
    def test_partial_then_recapture(self):
        state = {'version': 0}
        model = SimpleNamespace(training=False)
        with patch('qwen35_adaptive_cache.PartialPrefill.capture', side_effect=lambda *_: FakeSnapshot(state)):
            adaptive = AdaptivePartialPrefill(model, torch.tensor([[1]]), 0)
            self.assertEqual(adaptive.rebuild(), ('partial', {'partial': 0}))
            state['version'] = 1
            self.assertEqual(adaptive.rebuild(), ('recapture', {'version': 1}))
            self.assertEqual(adaptive.rebuild(), ('partial', {'partial': 1}))
            model.training = True
            with self.assertRaisesRegex(RuntimeError, 'evaluation mode'):
                adaptive.rebuild()


if __name__ == '__main__':
    unittest.main()
