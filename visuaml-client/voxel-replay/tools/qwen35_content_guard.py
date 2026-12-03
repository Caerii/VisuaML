"""Experimental CPU content check around a Qwen3.5 partial prefill.

This detects byte changes to enumerated upstream tensors, but cannot protect
against concurrent mutation or untracked runtime state. It is not a security
boundary or a replacement for an authenticated execution environment.
"""
from hashlib import sha256
import json

import torch


def upstream_digest(snapshot):
    text = snapshot._model.model.language_model
    tensors = [('embedding.' + name, tensor) for name, tensor in text.embed_tokens.named_parameters()]
    for i, layer in enumerate(text.layers[:snapshot.boundary]):
        tensors.extend((f'layer.{i}.parameter.{name}', tensor) for name, tensor in layer.named_parameters())
    tensors.extend(('buffer.' + name, tensor) for name, tensor in text.named_buffers())
    h = sha256()
    h.update(json.dumps(text.config.to_dict(), sort_keys=True, default=str).encode())
    total = 0
    with torch.no_grad():
        for name, tensor in tensors:
            if tensor.device.type != 'cpu' or tensor.layout != torch.strided:
                raise ValueError('content checking supports dense CPU tensors only')
            h.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}\n'.encode())
            raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            h.update(memoryview(raw))
            total += raw.nbytes
    return h.hexdigest(), total


class ContentCheckedPrefill:
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self._digest, self.checked_bytes = upstream_digest(snapshot)

    def rebuild(self):
        if upstream_digest(self._snapshot)[0] != self._digest:
            raise RuntimeError('upstream content changed; recapture required')
        return self._snapshot.rebuild()
