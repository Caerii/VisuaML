"""Cache a matched transformer prefix and replay the exact recorded suffix."""
from contextlib import ExitStack
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ResidualSuffix:
    hidden: torch.Tensor
    final: torch.Tensor
    readout: torch.Tensor
    records: tuple
    norm: torch.nn.Module

    @torch.no_grad()
    def score(self, edit=None):
        return self._score(edit)

    def _score(self, edit):
        return (self._terminal(edit).to(torch.float64)*self.readout).sum(dim=-1)

    @torch.no_grad()
    def final_activations(self, edit=None):
        """Return the original final normalized activations for selected positions."""
        return self._terminal(edit)

    def _terminal(self, edit):
        states = self.hidden
        batch = torch.arange(len(states), device=states.device)
        if edit is not None:
            states = states.clone()
            states[batch, self.final] = states[batch, self.final] + edit.to(states.dtype)
        for block, args, kwargs in self.records:
            output = block(states, *args, **kwargs)
            states = output[0] if isinstance(output, tuple) else output
        return self.norm(states)[batch, self.final]

    def gradient(self, edit):
        variable = edit.detach().to(self.hidden.dtype).requires_grad_(True)
        return torch.autograd.grad(self._score(variable).sum(), variable)[0].to(torch.float64)

    @property
    def last_states(self):
        return self.hidden[torch.arange(len(self.hidden), device=self.hidden.device), self.final].to(torch.float64)


@torch.no_grad()
def capture_suffix(probe, encoding, keys, layer):
    """Capture installed GPT-2/Qwen block arguments with caching disabled."""
    if probe.model.training:
        raise ValueError("suffix capture requires evaluation mode")
    if type(layer) is not int or not 0 <= layer < len(probe.blocks)-1:
        raise ValueError("capture needs a valid block with at least one successor")
    records = []
    hidden = None

    def capture(block, args, kwargs):
        nonlocal hidden
        if not args or not isinstance(args[0], torch.Tensor):
            raise ValueError("expected hidden states as first positional block argument")
        if hidden is None:
            hidden = args[0].detach()
        records.append((block, args[1:], dict(kwargs)))

    remaining = tuple(probe.blocks[layer+1:])
    with ExitStack() as scope:
        for block in remaining:
            hook = block.register_forward_pre_hook(capture, with_kwargs=True)
            scope.callback(hook.remove)
        model_result = probe.model(**encoding, use_cache=False).last_hidden_state
    if hidden is None or tuple(row[0] for row in records) != remaining:
        raise RuntimeError("unexpected decoder execution order")
    final = encoding["attention_mask"].sum(dim=1)-1
    direction = probe.head[keys[:, 0]]-probe.head[keys[:, 1]]
    norm = probe.model.ln_f if hasattr(probe.model, "ln_f") else probe.model.norm
    tape = ResidualSuffix(hidden, final, direction, tuple(records), norm)
    scored = (model_result[torch.arange(len(keys)), final].to(torch.float64)*direction).sum(dim=-1)
    return tape, scored
