"""Transport an optimizer across a fixed change of hidden channel basis."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ChannelBasis:
    """For adjacent value and output factors, E -> G E and R -> R G^-1."""

    gauge: torch.Tensor
    inverse: torch.Tensor

    @classmethod
    def from_matrix(cls, gauge):
        if gauge.ndim != 2 or gauge.shape[0] != gauge.shape[1] or not torch.isfinite(gauge).all():
            raise ValueError("expected a finite square change of basis")
        matrix = gauge.detach().clone()
        return cls(matrix, torch.linalg.inv(matrix))

    def factors(self, encoder, readout):
        return self.gauge @ encoder, readout @ self.inverse

    def pull_gradients(self, encoder_gradient, readout_gradient):
        return self.gauge.T @ encoder_gradient, readout_gradient @ self.inverse.T

    def coordinate_map(self):
        """Identify exact monomial maps for diagonal optimizer state migration."""
        occupied = self.gauge != 0
        if not (occupied.sum(dim=1).eq(1).all() and occupied.sum(dim=0).eq(1).all()):
            raise ValueError("the basis mixes coordinates")
        permutation = occupied.to(torch.int64).argmax(dim=1)
        scale = self.gauge[torch.arange(len(permutation), device=permutation.device), permutation]
        return permutation, scale


class SourceBasisOptimizer:
    """Keep native parameters and optimizer state while running a rewritten model.

    The optimizer owns the complete source parameter list. The executable
    parameters use the same order, with only the final two factors rewritten.
    """

    def __init__(self, optimizer, source, executable, basis):
        if len(source) != len(executable) or len(source) < 2:
            raise ValueError("expected matching parameter lists ending in the two factors")
        owned = tuple(parameter for group in optimizer.param_groups for parameter in group["params"])
        if len(owned) != len(source) or any(a is not b for a, b in zip(owned, source, strict=True)):
            raise ValueError("the source list must match the optimizer's parameters")
        self.optimizer = optimizer
        self.source = tuple(source)
        self.executable = tuple(executable)
        self.rebase(basis)

    @torch.no_grad()
    def rebase(self, basis):
        """Replace the absolute source-to-executable map without losing history."""
        self.basis = basis
        self._synchronize()

    def _synchronize(self):
        moved = (*self.source[:-2], *self.basis.factors(*self.source[-2:]))
        for parameter, value in zip(self.executable, moved, strict=True):
            parameter.copy_(value)

    @torch.no_grad()
    def step(self):
        gradients = tuple(weight.grad for weight in self.executable)
        if any(grad is None for grad in gradients):
            raise ValueError("all executable parameters require a gradient")
        pulled = self.basis.pull_gradients(*gradients[-2:])
        for parameter, grad in zip(self.source, (*gradients[:-2], *pulled), strict=True):
            parameter.grad = grad.detach().clone()
        self.optimizer.step()
        self._synchronize()


class MonomialAdam:
    """Store Adam moments in the executable coordinates after a monomial rewrite.

    This adapter supports a single stock Adam parameter group with ordinary
    first and second moments and no weight decay, AMSGrad, or maximize mode.
    """

    def __init__(self, optimizer, source, executable, basis):
        if len(optimizer.param_groups) != 1:
            raise ValueError("expected one Adam parameter group")
        config = optimizer.param_groups[0]
        if (not isinstance(optimizer, torch.optim.Adam) or config["weight_decay"] != 0
                or config["amsgrad"] or config["maximize"]):
            raise ValueError("expected Adam without decay, AMSGrad, or maximize")
        permutation, scale = basis.coordinate_map()
        self.parameters = tuple(executable)
        self.lr, self.betas, self.eps = config["lr"], config["betas"], config["eps"]
        self.scales = (*[torch.ones_like(x) for x in source[:-2]],
                       scale[:, None], (1/scale)[None, :])
        self.states = []
        for i, (parameter, factor) in enumerate(zip(source, self.scales, strict=True)):
            state = optimizer.state[parameter]
            first, second = state["exp_avg"], state["exp_avg_sq"]
            if i == len(source)-2:
                first, second = first[permutation], second[permutation]
            elif i == len(source)-1:
                first, second = first[:, permutation], second[:, permutation]
            self.states.append([int(state["step"].item()), first.clone()/factor, second.clone()/factor.square()])

    @torch.no_grad()
    def step(self):
        b1, b2 = self.betas
        for parameter, scale, state in zip(self.parameters, self.scales, self.states, strict=True):
            if parameter.grad is None:
                raise ValueError("all executable parameters require a gradient")
            state[0] += 1
            t, first, second = state
            first.lerp_(parameter.grad, 1-b1)
            second.mul_(b2).addcmul_(parameter.grad, parameter.grad, value=1-b2)
            absolute_scale = scale.abs()
            denom = second.sqrt()/(1-b2**t)**.5 + self.eps/absolute_scale
            parameter.add_(-self.lr/(1-b1**t)*absolute_scale*first/denom)


class MonomialAdamW(MonomialAdam):
    """Transport AdamW through a signed permutation and per-coordinate scaling.

    Decoupled decay acts on parameters, so it commutes with this linear map.
    The learning-rate and epsilon corrections inherited from MonomialAdam apply
    only to the adaptive gradient update; decay uses the source learning rate.
    Like MonomialAdam, this is a fixed-basis, single-group research adapter.
    """

    def __init__(self, optimizer, source, executable, basis):
        if not isinstance(optimizer, torch.optim.AdamW) or len(optimizer.param_groups) != 1:
            raise ValueError('expected one AdamW parameter group')
        config = optimizer.param_groups[0]
        if config['amsgrad'] or config['maximize'] or config['differentiable']:
            raise ValueError('AMSGrad, maximize and differentiable mode are unsupported')
        owned = config['params']
        if len(owned) != len(source) or any(a is not b for a, b in zip(owned, source, strict=True)):
            raise ValueError('source must match the optimizer parameters')
        # Reuse the Adam state migration without modifying the supplied optimizer.
        # Adam and AdamW have the same state layout; the temporary Adam config
        # contains only metadata and is not used to perform an update.
        shadow = torch.optim.Adam(source, lr=config['lr'], betas=config['betas'],
                                  eps=config['eps'], weight_decay=0)
        shadow.state.update(optimizer.state)
        super().__init__(shadow, source, executable, basis)
        self.weight_decay = config['weight_decay']

    @torch.no_grad()
    def step(self):
        if any(parameter.grad is None for parameter in self.parameters):
            raise ValueError('all executable parameters require a gradient')
        for parameter in self.parameters:
            parameter.mul_(1 - self.lr * self.weight_decay)
        super().step()
