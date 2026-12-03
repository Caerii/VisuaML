import unittest
from types import SimpleNamespace

import torch
from torch import nn

from qwen35_partial_cache import PartialPrefill


class PartialCacheGuards(unittest.TestCase):
    def make_snapshot(self):
        text = SimpleNamespace(embed_tokens=nn.Embedding(4, 3),
                               layers=nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)]))
        model = SimpleNamespace(training=False, model=SimpleNamespace(language_model=text))
        snapshot = PartialPrefill(model, 1, torch.zeros(1, 2, 3), None, None)
        snapshot._versions = snapshot._signature()
        return snapshot, model, text

    def test_rejects_upstream_mutation(self):
        snapshot, _, text = self.make_snapshot()
        with torch.no_grad():
            text.layers[0].weight.add_(1.)
        with self.assertRaisesRegex(RuntimeError, 'recapture required'):
            snapshot.rebuild()

    def test_rejects_training_mode(self):
        snapshot, model, _ = self.make_snapshot()
        model.training = True
        with self.assertRaisesRegex(RuntimeError, 'recapture required'):
            snapshot.rebuild()


if __name__ == '__main__':
    unittest.main()
