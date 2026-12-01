"""Bounded mixed interventions on named ports of a scalar or tensor readout."""
from itertools import combinations

import numpy as np


class AnchoredInterventions:
    """Memoize experimental vertices shared by multiple mixed contrasts."""

    def __init__(self, readout, probes):
        values = np.array(probes, dtype=np.float64, copy=True)
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("provide a nonempty finite matrix of probe points")
        self._values = values
        self._readout = readout
        self._vertices = {}

    @property
    def observed_rows(self):
        return len(self._vertices) * len(self._values)

    def contrasts(self, port_sets):
        """Alternate responses over the enabled subsets of each named port set."""
        vertices_by_edge = []
        for ports in port_sets:
            edge = tuple(ports)
            if (not edge or len(set(edge)) != len(edge)
                    or any(type(i) is not int or not 0 <= i < self._values.shape[-1] for i in edge)):
                raise ValueError("provide distinct valid port indices for every contrast")
            subsets = tuple(subset for order in range(len(edge) + 1) for subset in combinations(sorted(edge), order))
            signs = np.array([(-1.) ** (len(edge) - len(subset)) for subset in subsets])
            vertices_by_edge.append((subsets, signs))
        missing = sorted({subset for subsets, _ in vertices_by_edge for subset in subsets} - self._vertices.keys())
        if missing:
            mask = np.zeros((len(missing), self._values.shape[-1]), dtype=bool)
            for i, enabled in enumerate(missing):
                mask[i, list(enabled)] = True
            probe_rows = np.where(mask[:, None], self._values[None], 0.)
            observed = np.asarray(self._readout(probe_rows.reshape(-1, self._values.shape[-1])))
            if observed.shape[:1] != (len(missing) * len(self._values),) or not np.isfinite(observed).all():
                raise ValueError("readout must return finite responses aligned with the probe batch")
            self._vertices.update(zip(missing, observed.reshape(len(missing), len(self._values), *observed.shape[1:]),
                                      strict=True))
        return tuple(np.tensordot(signs, np.stack([self._vertices[key] for key in subsets]), axes=1)
                     for subsets, signs in vertices_by_edge)


def witness_bound(order, pointwise_error):
    """Worst-case error of the alternating sum under a pointwise noise cap."""
    if type(order) is not int or order < 1 or not np.isfinite(pointwise_error) or pointwise_error < 0:
        raise ValueError("provide a positive order and a finite nonnegative error cap")
    return 2**order * pointwise_error
