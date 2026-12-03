"""Total-variation cost of making a selected outcome a probability maximizer.

The returned bracket has an exact-arithmetic interpretation; ordinary torch
floating point is not an outward-rounded numerical proof.
"""
import torch


def winner_tv_bracket(probabilities, target, iterations=60):
    """Bracket infimum TV needed to make target tied for largest probability.

    The target is raised to threshold t while every probability exceeding t is
    reduced to t; all other entries remain unchanged. The threshold solves
    sum_i max(p_i-t,0) = t-p_target. Input is a one-dimensional distribution.
    A strict unique winner can approach this infimum arbitrarily closely.
    """
    if probabilities.ndim!=1 or probabilities.numel()==0:
        raise ValueError('probabilities must be a nonempty vector')
    if not probabilities.is_floating_point():
        raise ValueError('probabilities must be floating point')
    if not isinstance(target,int) or target<0 or target>=probabilities.numel():
        raise ValueError('target index is out of range')
    if iterations<1:raise ValueError('iterations must be positive')
    p=probabilities.double()
    if not bool(torch.isfinite(p).all()) or bool((p<0).any()) or abs(float(p.sum())-1.)>1e-8:
        raise ValueError('probabilities must be finite, nonnegative and sum to one')
    original=p[target];left=original;right=p.max()
    for _ in range(iterations):
        middle=(left+right)/2
        excess=(p-middle).clamp_min(0).sum()-(middle-original)
        left=torch.where(excess>0,middle,left)
        right=torch.where(excess>0,right,middle)
    return (left-original).clamp_min(0),(right-original).clamp_min(0)
