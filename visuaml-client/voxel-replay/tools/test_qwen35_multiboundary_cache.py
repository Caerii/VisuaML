import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from qwen35_multiboundary_cache import MultiBoundaryPrefill


class FakeSnapshot:
    def __init__(self, model, boundary, activation, cache, versions):
        self._model, self.boundary, self._activation, self._cache = model, boundary, activation, cache
        self._versions = versions

    @property
    def activation_bytes(self):
        return self._activation.numel() * self._activation.element_size()

    def _signature(self):
        layers = self._model.model.language_model.layers
        return tuple((id(p), p._version) for layer in layers[:self.boundary] for p in layer.parameters())

    @classmethod
    def capture(cls, model, ids, boundary):
        x = ids.float()
        saved = None
        for i, layer in enumerate(model.model.language_model.layers):
            if i == boundary:
                saved = x.detach().clone()
            x = layer(x)
        obj = cls(model, boundary, saved, {'value': 1}, None)
        obj._versions = obj._signature()
        return obj

    def rebuild(self):
        x = self._activation
        for layer in self._model.model.language_model.layers[self.boundary:]:
            x = layer(x)
        return {'value': 1}


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])
        self.eval()


class MultiBoundaryTests(unittest.TestCase):
    def test_selects_deepest_valid_and_refreshes_downstream(self):
        model = FakeModel()
        with patch('qwen35_multiboundary_cache.PartialPrefill', FakeSnapshot):
            multi = MultiBoundaryPrefill(model, torch.ones(1, 2), (1, 2))
            action, boundary, returned = multi.rebuild()
            self.assertEqual((action, boundary), ('partial', 2))
            returned['value'] = 99
            with torch.no_grad():
                model.model.language_model.layers[1].weight.add_(1.)
            self.assertEqual(multi.rebuild()[:2], ('partial', 1))
            self.assertEqual(multi.rebuild()[:2], ('partial', 2))
            with torch.no_grad():
                model.model.language_model.layers[0].weight.add_(1.)
            self.assertEqual(multi.rebuild()[:2], ('recapture', None))

    def test_invalid_boundaries(self):
        model = FakeModel()
        for values in ((), (2, 1), (1, 1), (-1,), (4,), (True,)):
            with self.assertRaises(ValueError):
                MultiBoundaryPrefill(model, torch.ones(1, 2), values)


if __name__ == '__main__':
    unittest.main()
