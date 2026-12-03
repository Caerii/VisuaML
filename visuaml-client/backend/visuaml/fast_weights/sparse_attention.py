"""Differentiable fixed-query surrogate for sparse cache edits."""

import torch


def sparse_attention_components(probability, values, remainder, key_shift, value_shift):
    """Return key-only, value-only and mixed shifts for selected slots.

    `remainder` holds the original mass of the untouched slots and their
    weighted value sum. All preceding dimensions can be batched. Probabilities
    refer to the complete clean softmax before selecting the edited slots.
    """
    rest_mass, rest_read = remainder
    logits = probability.log() + key_shift
    rest_logit = rest_mass.log().unsqueeze(-1)
    weights = torch.softmax(torch.cat([logits, rest_logit], dim=-1), dim=-1)
    selected, rest_weight = weights[..., :-1], weights[..., -1:]
    safe_mass = torch.where(rest_mass > 0, rest_mass, torch.ones_like(rest_mass))
    rest_mean = rest_read / safe_mass.unsqueeze(-1)
    difference = selected - probability
    key = (difference.unsqueeze(-1) * values).sum(dim=-2) + (rest_weight-rest_mass.unsqueeze(-1))*rest_mean
    value = (probability.unsqueeze(-1) * value_shift).sum(dim=-2)
    mixed = (difference.unsqueeze(-1) * value_shift).sum(dim=-2)
    return key, value, mixed
