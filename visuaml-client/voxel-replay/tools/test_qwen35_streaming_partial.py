import unittest

import torch
from torch import nn

from qwen35_streaming_partial import StreamingPartialPrefill


class FakeSnapshot:
    def __init__(self):
        self._model = nn.Linear(2, 2).eval()
        self._cache = {'value': 1}
        self._activation = torch.zeros(1, 2, 2)
        self.upstream_stale = False

    @property
    def activation_bytes(self):
        return self._activation.numel() * self._activation.element_size()

    def rebuild(self):
        if self.upstream_stale:
            raise RuntimeError('upstream parameters changed; recapture required')
        return {'value': 2}


class StreamingGuardTests(unittest.TestCase):
    def test_rejects_stale_until_refresh(self):
        snapshot = FakeSnapshot()
        stream = StreamingPartialPrefill(snapshot)
        with torch.no_grad():
            snapshot._model.weight.add_(1.)
        with self.assertRaisesRegex(RuntimeError, 'refresh or recapture'):
            stream.advance(torch.tensor([[1]]))
        stream.refresh()
        self.assertEqual(stream.cache_copy(), {'value': 2})

    def test_upstream_failure_propagates(self):
        snapshot = FakeSnapshot()
        stream = StreamingPartialPrefill(snapshot)
        snapshot.upstream_stale = True
        with self.assertRaisesRegex(RuntimeError, 'recapture required'):
            stream.refresh()


if __name__ == '__main__':
    unittest.main()
