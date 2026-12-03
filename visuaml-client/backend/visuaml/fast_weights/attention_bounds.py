"""Conservative softmax-expectation bounds for independent logit intervals.

This computes an exact-arithmetic bracket, not a floating-point certificate.
"""
import torch


def softmax_box_min(lower, upper, values, iterations=48):
    """Return lower/upper brackets on min softmax(z) dot values.

    Inputs share a final record dimension and broadcast elsewhere. Each logit
    independently ranges over [lower, upper]. The true answer is bracketed in
    real arithmetic. Floating-point callers need an additional error analysis.
    """
    if iterations < 1:
        raise ValueError('iterations must be positive')
    lower, upper, values = torch.broadcast_tensors(lower, upper, values)
    if lower.shape[-1] == 0 or not all(bool(torch.isfinite(t).all()) for t in (lower,upper,values)):
        raise ValueError('inputs must be finite and contain at least one record')
    if bool((lower > upper).any()):
        raise ValueError('lower logits must not exceed upper logits')
    left=values.amin(-1);right=values.amax(-1)
    for _ in range(iterations):
        mid=(left+right)/2
        difference=values-mid.unsqueeze(-1)
        logs=torch.where(difference>=0,lower,upper)
        magnitude=difference.abs().log()
        positive=(logs+magnitude).masked_fill(difference<=0,-torch.inf).logsumexp(-1)
        negative=(logs+magnitude).masked_fill(difference>=0,-torch.inf).logsumexp(-1)
        below=positive>=negative
        left=torch.where(below,mid,left)
        right=torch.where(below,right,mid)
    return left,right
