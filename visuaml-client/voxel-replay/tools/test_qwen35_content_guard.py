import unittest
from types import SimpleNamespace

import torch
from torch import nn

from qwen35_content_guard import ContentCheckedPrefill, upstream_digest


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(4, 3)
        self.layers = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])
        self.register_buffer('position', torch.tensor([1., 2.]))
        self.config = SimpleNamespace(to_dict=lambda: {'mode': 'text'})


class FakeSnapshot:
    def __init__(self):
        self.boundary = 1
        self._model = SimpleNamespace(model=SimpleNamespace(language_model=Text()))

    def rebuild(self):
        return 'ok'


class ContentGuardTests(unittest.TestCase):
    def test_data_mutation_changes_digest_without_version(self):
        snapshot = FakeSnapshot()
        param = snapshot._model.model.language_model.layers[0].weight
        version = param._version
        before, size = upstream_digest(snapshot)
        param.data.add_(1.)
        self.assertEqual(version, param._version)
        self.assertNotEqual(before, upstream_digest(snapshot)[0])
        self.assertGreater(size, 0)

    def test_rejects_buffer_change(self):
        snapshot = FakeSnapshot()
        guard = ContentCheckedPrefill(snapshot)
        self.assertEqual(guard.rebuild(), 'ok')
        snapshot._model.model.language_model.position.add_(1.)
        with self.assertRaisesRegex(RuntimeError, 'recapture required'):
            guard.rebuild()


if __name__ == '__main__':
    unittest.main()
