import unittest

import torch
from torch import nn

from qwen35_buffered_stream import BufferedOwnedStreaming


class FakeSnapshot:
    def __init__(self):
        self._model = nn.Linear(2, 2).eval()
        self._cache = {'value': 1}
        self._activation = torch.zeros(1, 2, 2)
        self.fail = False

    @property
    def activation_bytes(self):
        return self._activation.numel() * self._activation.element_size()

    def rebuild(self):
        if self.fail:
            raise RuntimeError('rebuild failed')
        return {'tokens': self._activation.shape[1]}


class BufferedStreamTests(unittest.TestCase):
    def test_flush_preserves_length_and_memory(self):
        snapshot = FakeSnapshot()
        stream = BufferedOwnedStreaming(snapshot)
        stream._commit_activation(torch.ones(1, 1, 2))
        self.assertEqual(stream.token_count, 3)
        self.assertEqual(stream.activation_bytes, 24)
        stream.refresh()
        self.assertEqual(stream.token_count, 3)
        self.assertEqual(stream.cache_copy(), {'tokens': 3})
        self.assertEqual(len(stream._chunks), 0)

    def test_failed_refresh_restores_unflushed_snapshot(self):
        snapshot = FakeSnapshot()
        stream = BufferedOwnedStreaming(snapshot)
        stream._commit_activation(torch.ones(1, 1, 2))
        snapshot.fail = True
        with self.assertRaisesRegex(RuntimeError, 'rebuild failed'):
            stream.refresh()
        self.assertEqual(snapshot._activation.shape[1], 2)
        self.assertEqual(stream.token_count, 3)
        self.assertEqual(stream.cache_copy(), {'value': 1})


if __name__ == '__main__':
    unittest.main()
