"""Reference fast-weight algebra in key-by-value layout."""
from dataclasses import dataclass

import numpy as np


def update(state, key, value, retention, strength):
    decayed = retention * state
    return decayed + strength * np.outer(key, value - key @ decayed)


def transition(vector, key, retention, strength):
    return retention * (vector - strength * key * (key @ vector))


def effective_queries(keys, retention, strength, queries):
    """Pull each read back to the initial state, holding operators fixed."""
    result = []
    for t, query in enumerate(queries):
        address = query.copy()
        for j in range(t, -1, -1):
            address = transition(address, keys[j], retention[j], strength[j])
        result.append(address)
    return np.asarray(result)


def contributions(initial, keys, values, retention, strength, final_query):
    """Return initial and per-write contributions to the final read."""
    address = final_query.copy()
    writes = []
    for t in range(len(keys) - 1, -1, -1):
        writes.append(strength[t] * (keys[t] @ address) * values[t])
        address = transition(address, keys[t], retention[t], strength[t])
    return address @ initial, np.asarray(writes[::-1])


@dataclass(frozen=True)
class Edit:
    matrix: np.ndarray | None
    protected_rank: int
    residual_address: float
    address_fraction: float
    target_error: float | None
    protection_error: float | None


def protected_edit(query, desired, protected, rtol=1e-9):
    """Find the minimum-Frobenius state change for one desired read."""
    query, desired, protected = (
        np.asarray(x, dtype=np.float64) for x in (query, desired, protected)
    )
    if protected.ndim != 2 or protected.shape[1] != query.size:
        raise ValueError("Protected queries must be rows in the target address space.")
    if not all(np.isfinite(a).all() for a in (query, desired, protected)):
        raise ValueError("Edit constraints must be finite.")
    _, spectrum, directions = np.linalg.svd(protected, full_matrices=False)
    rank = int(np.count_nonzero(spectrum > (spectrum[0] * rtol if spectrum.size else 0)))
    basis = directions[:rank]
    free_address = query - (basis @ query) @ basis
    free_norm = np.linalg.norm(free_address)
    query_norm = np.linalg.norm(query)
    fraction = float(free_norm / query_norm) if query_norm else 0.0
    if np.linalg.norm(desired) == 0:
        matrix = np.zeros((query.size, desired.size))
    elif fraction <= rtol:
        return Edit(None, rank, float(free_norm), fraction, None, None)
    else:
        matrix = np.outer(free_address, desired) / free_norm**2
    return Edit(
        matrix, rank, float(free_norm), fraction,
        float(np.linalg.norm(query @ matrix - desired)),
        float(np.linalg.norm(protected @ matrix)),
    )


def multi_query_edit(queries, desired, rtol=1e-9):
    """Return a minimum-norm solution or its irreducible residual."""
    u, spectrum, vh = np.linalg.svd(queries, full_matrices=False)
    rank = int(np.count_nonzero(spectrum > spectrum[0] * rtol)) if spectrum.size else 0
    coefficients = u[:, :rank].T @ desired
    residual = np.linalg.norm(desired - u[:, :rank] @ coefficients)
    if residual > rtol * max(np.linalg.norm(desired), 1.0):
        return None, rank, float(residual)
    return vh[:rank].T @ (coefficients / spectrum[:rank, None]), rank, float(residual)
