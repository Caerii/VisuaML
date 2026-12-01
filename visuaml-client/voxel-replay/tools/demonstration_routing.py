"""Select worked examples and resolve routes from their observed responses."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RouteDecision:
    candidates: tuple[int, ...]
    rms_errors: tuple[float, ...]

    @property
    def route(self):
        return self.candidates[0] if len(self.candidates) == 1 else None


def compatible_routes(predictions, observations, rms_limits):
    """Find all represented routes consistent with their supplied RMS limits."""
    models = np.asarray(predictions, dtype=np.float64)
    observed = np.asarray(observations, dtype=np.float64)
    limits = np.asarray(rms_limits, dtype=np.float64)
    if models.ndim < 2 or models.shape[1:] != observed.shape or not observed.size:
        raise ValueError("provide one prediction array per route, matching nonempty observations")
    if limits.shape != (len(models),) or not len(limits) or np.any(limits < 0):
        raise ValueError("provide a nonnegative error limit per route")
    if not all(np.isfinite(array).all() for array in (models, observed, limits)):
        raise ValueError("responses and error limits must be finite")
    errors = np.sqrt(np.mean(np.square(models.reshape(len(models), -1) - observed.ravel()), axis=1))
    return RouteDecision(tuple(np.flatnonzero(errors <= limits).tolist()), tuple(errors.tolist()))


def excludes_zero(observations, error_cap):
    """An observed coordinate outside the pointwise bound rules out zero."""
    observed = np.asarray(observations, dtype=np.float64)
    if not observed.size or not np.isfinite(observed).all() or not np.isfinite(error_cap) or error_cap < 0:
        raise ValueError("provide finite observations and a nonnegative pointwise bound")
    return bool(np.max(np.abs(observed)) > error_cap)


def probe_order(predictions, budget):
    """Greedily increase the smallest accumulated pairwise separation.

    Predictions have axes route, proposed demonstration, and output coordinates.
    Measurements of the actual response are unavailable to this function.
    """
    models = np.asarray(predictions, dtype=np.float64)
    if models.ndim != 3 or models.shape[0] < 2 or not models.shape[2] or not np.isfinite(models).all():
        raise ValueError("provide finite predictions for at least two routes")
    if type(budget) is not int or not 0 <= budget <= models.shape[1]:
        raise ValueError("budget must be within the demonstration pool")
    left, right = np.triu_indices(len(models), k=1)
    differences = np.mean(np.square(models[left] - models[right]), axis=-1)
    chosen = []
    accumulated = np.zeros(len(left))
    for _ in range(budget):
        proposal = accumulated[:, None] + differences
        order = np.lexsort((np.arange(proposal.shape[1]), -proposal.sum(axis=0), -proposal.min(axis=0)))
        pick = next(int(idx) for idx in order if idx not in chosen)
        accumulated = proposal[:, pick]
        chosen.append(pick)
    return tuple(chosen)
