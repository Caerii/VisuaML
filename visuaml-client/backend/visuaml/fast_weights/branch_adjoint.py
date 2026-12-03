"""Exact backward-row compression for objectives on independent batch branches."""

import torch


def independent_query_rows(outputs, parameters):
    """Return flattened Jacobian rows from a branch-separated computation.

    `outputs[i]` contains scalar scores which depend on `parameters[i]` only.
    The function differentiates the sum of the active branch scores at each
    depth. The disjoint parameter slices hold their separate gradients.
    """
    if len(outputs) != len(parameters) or not outputs or any(not row for row in outputs):
        raise ValueError("Each independent parameter branch must have at least one scalar score.")
    depth = max(map(len, outputs))
    by_branch = [[] for _ in outputs]
    for step in range(depth):
        active = [(i, row[step]) for i, row in enumerate(outputs) if step < len(row)]
        combined = torch.stack([score for _,score in active]).sum()
        adj = torch.autograd.grad(combined, parameters, retain_graph=step+1 < depth)[0]
        for i, _ in active:
            by_branch[i].append(adj[i].flatten())
    return torch.stack([gradient for row in by_branch for gradient in row])
