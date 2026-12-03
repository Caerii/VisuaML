import unittest
from types import SimpleNamespace

import torch
from torch import nn

from qwen35_owned_stream import OwnedStreamingPartialPrefill


class FailingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Identity()])
        self.model.language_model.config = SimpleNamespace(pad_token_id=None)
        self.eval()

    def forward(self, **kwargs):
        kwargs['past_key_values']['mutated'] = True
        raise RuntimeError('simulated interrupted decode')


class FakeSnapshot:
    def __init__(self):
        self._model = FailingModel()
        self._cache = {'mutated': False}
        self._activation = torch.zeros(1, 2, 2)
        self.boundary = 0

    @property
    def activation_bytes(self):
        return self._activation.numel() * self._activation.element_size()


class OwnedStreamTests(unittest.TestCase):
    def test_bad_input_does_not_invalidate(self):
        stream = OwnedStreamingPartialPrefill(FakeSnapshot())
        with self.assertRaises(ValueError):
            stream.advance(torch.tensor([[1, 2]]))
        self.assertEqual(stream.cache_copy(), {'mutated': False})

    def test_failed_inplace_decode_invalidates_every_access_path(self):
        stream = OwnedStreamingPartialPrefill(FakeSnapshot())
        with self.assertRaisesRegex(RuntimeError, 'simulated interrupted'):
            stream.advance(torch.tensor([[1]]))
        for access in (stream.cache_copy, stream.refresh, lambda: stream.advance(torch.tensor([[1]]))):
            with self.assertRaisesRegex(RuntimeError, 'cache invalidated'):
                access()


if __name__ == '__main__':
    unittest.main()
