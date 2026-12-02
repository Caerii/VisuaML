"""Frozen matched-context residual backend. The key/value cache stays disabled."""

from contextlib import ExitStack
from dataclasses import dataclass
import math

import torch
from transformers import AutoModelForCausalLM

from .common import ATOL, CHECKPOINTS, WINDOW, snapshot

BITS = math.log(2)


@dataclass
class Suffix:
    owner: object
    hidden: torch.Tensor
    records: list
    token_index: int
    count: int

    def states(self, delta=None):
        value = self.hidden
        if delta is not None:
            value = value.clone()
            value[:, self.token_index] += delta.to(value.dtype)
        for block, args, kwargs in self.records:
            result = block(value, *args, **kwargs)
            value = result[0] if isinstance(result, tuple) else result
        return self.owner.norm(value)

    def terminal(self, delta=None):
        value = self.states(delta)
        return value[:, self.token_index : self.token_index + self.count]


class Backend:
    def __init__(self, alias, device):
        self.alias = alias
        self.device = torch.device(device)
        self.layer = CHECKPOINTS[alias][2]
        model = (
            AutoModelForCausalLM.from_pretrained(
                snapshot(alias),
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        model.requires_grad_(False)
        self.model, self.head = (
            model.base_model,
            model.get_output_embeddings().weight.detach(),
        )
        self.blocks = self.model.h if alias == "gpt2" else self.model.layers
        self.norm = self.model.ln_f if alias == "gpt2" else self.model.norm

    def tensor(self, ids):
        return torch.tensor(ids, device=self.device, dtype=torch.long)

    def encoding(self, ids, start=0):
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "position_ids": torch.arange(
                start, start + ids.shape[1], device=self.device
            )[None].expand(len(ids), -1),
            "use_cache": False,
        }

    @torch.no_grad()
    def capture(self, ids, count, token_index=WINDOW - 1):
        records = []
        hidden = None

        def record(block, args, kwargs):
            nonlocal hidden
            if hidden is None:
                hidden = args[0].detach()
            records.append((block, args[1:], dict(kwargs)))

        with ExitStack() as scope:
            for block in self.blocks[self.layer :]:
                hook = block.register_forward_pre_hook(record, with_kwargs=True)
                scope.callback(hook.remove)
            original = self.model(**self.encoding(ids)).last_hidden_state
        tape = Suffix(self, hidden, records, token_index, count)
        replay = tape.states()
        torch.testing.assert_close(original, replay, atol=ATOL, rtol=0)
        return tape, original

    @torch.no_grad()
    def forward(self, ids, count, delta=None, embedding=None, local=False):
        start = WINDOW - 16 if local else 0
        pos = 15 if local else WINDOW - 1
        if delta is not None and embedding is not None:
            raise ValueError("Choose one scoped hook.")
        with ExitStack() as scope:
            if delta is not None:

                def intervene(_, args):
                    value = args[0].clone()
                    value[:, pos] += delta.to(value.dtype)
                    return value, *args[1:]

                scope.callback(
                    self.blocks[self.layer].register_forward_pre_hook(intervene).remove
                )
            if embedding is not None:

                def embed(_, _args, output):
                    changed = output.clone()
                    changed[:, pos] += embedding
                    return changed

                scope.callback(
                    self.model.get_input_embeddings()
                    .register_forward_hook(embed)
                    .remove
                )
            h = self.model(**self.encoding(ids, start)).last_hidden_state
        return h[:, pos : pos + count], h[:, :pos]

    def logp(self, states):
        return (states @ self.head.T).log_softmax(-1)

    def nll(self, logp, targets):
        return -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) / BITS

    def kl(self, donor, result):
        return (donor.exp() * (donor - result)).sum(-1)

    def gradient(self, tape, origin, desired):
        # VJP of -KL(desired || origin), with the distribution held fixed.
        cotangent = (desired.exp() - origin.exp()) @ self.head
        change = torch.zeros_like(tape.hidden[:, tape.token_index], requires_grad=True)
        h = tape.terminal(change)[:, 0]
        return torch.autograd.grad((h * cotangent).sum(), change)[0].detach()
