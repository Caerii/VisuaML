"""Canonical observable forms for exact periodic linear systems.

A phase input is injected as the initial state at that phase. Observation
precedes transition. Inputs, output coordinates and phase order are external.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isqrt

import numpy as np

from periodic_observable_certificate import (
    LinearCycle, _FieldBasis, _cycle, _field_matrix, _integer_rows,
    certify_periodic, verify_invariant,
)


@dataclass(frozen=True, order=True)
class ObservableForm:
    transition: tuple[tuple[int, ...], ...]
    observation: tuple[tuple[int, ...], ...]
    injection: tuple[tuple[int, ...], ...]

    @property
    def dimension(self):
        return len(self.transition)


@dataclass(frozen=True)
class ObservableSignature:
    modulus: int
    input_count: int
    output_count: int
    phases: tuple[ObservableForm, ...]

    def digest(self):
        fields = ("observable-periodic-v1", self.modulus, self.input_count, self.output_count,
                  [(form.transition, form.observation, form.injection) for form in self.phases])
        return sha256(json.dumps(fields, separators=(",", ":")).encode("ascii")).hexdigest()

    def rotate(self, offset):
        offset %= len(self.phases)
        return ObservableSignature(self.modulus, self.input_count, self.output_count,
                                   self.phases[offset:]+self.phases[:offset])

    def phase_independent_key(self):
        """Canonicalize the cyclic phase order when phase zero is unspecified."""
        return min((self.rotate(i) for i in range(len(self.phases))), key=lambda item: item.phases)


def _validate(system, inputs, modulus):
    if type(modulus) is not int or not 2 <= modulus <= 65521 or any(
        modulus % k == 0 for k in range(2, isqrt(modulus)+1)
    ):
        raise ValueError("expected a prime modulus in [2, 65521]")
    transitions, observations = _cycle(system, modulus)
    matrices = tuple(_field_matrix(matrix, modulus) for matrix in inputs)
    width = len(transitions[0])
    if len(matrices) != len(transitions):
        raise ValueError("expected an input matrix at each phase")
    if not matrices[0].shape[1] or any(
        matrix.shape != (width, matrices[0].shape[1]) for matrix in matrices
    ):
        raise ValueError("all phases must have the same nonempty named input columns")
    if width * len(system.transitions) * (modulus - 1)**2 > np.iinfo(np.int64).max:
        raise ValueError("matrix products exceed the supported integer accumulation range")
    return transitions, observations, matrices


def _trace(transitions, observations, start, phase, steps, modulus):
    state = start
    rows = []
    for step in range(steps):
        slot = (phase+step) % len(transitions)
        rows.append(observations[slot] @ state % modulus)
        state = transitions[slot] @ state % modulus
    return np.stack(rows)


def _canonical_phase(samples, bound, modulus):
    """Use the first independent Hankel columns as latent coordinates."""
    output_count, input_count = samples.shape[1:]
    column_basis = _FieldBasis(modulus)
    selected = []
    for lag in range(bound):
        before = len(selected)
        for channel in range(input_count):
            column = samples[lag:lag+bound, :, channel].reshape(-1)
            column_basis.add(column)
            if len(column_basis.columns) != len(selected):
                selected.append((lag, channel))
        if len(selected) == before:
            # The next full lag is a shift of the previous span.
            break
    if not selected:
        return ObservableForm((), ((),)*output_count, ())

    first_read = np.column_stack(column_basis.columns)[:output_count]
    next_columns = np.column_stack([samples[lag+1:lag+1+bound, :, channel].reshape(-1)
                                    for lag, channel in selected])
    initial = samples[:bound].reshape(bound*output_count, input_count)

    def coordinates(columns):
        result = []
        for column in columns.T:
            residue, coords = column_basis.reduce(column)
            if np.any(residue):
                raise RuntimeError("observable span is not closed under its expected transition")
            result.append(coords)
        return np.column_stack(result)

    return ObservableForm(_integer_rows(coordinates(next_columns)), _integer_rows(first_read),
                          _integer_rows(coordinates(initial)))


def observable_signature(system, inputs, *, modulus=17):
    """Produce a complete canonical signature for anchored impulse behavior."""
    transitions, observations, inputs = _validate(system, inputs, modulus)
    bound = len(transitions)*len(transitions[0])
    phases = tuple(_canonical_phase(_trace(transitions, observations, value, phase, 2*bound, modulus),
                                    bound, modulus) for phase, value in enumerate(inputs))
    size = next(k for k in range(1, len(phases)+1)
                if len(phases)%k == 0 and phases == phases[:k]*(len(phases)//k))
    return ObservableSignature(modulus, inputs[0].shape[1], observations[0].shape[0], phases[:size])


def verify_signature(system, inputs, signature):
    """Check each canonical phase's behavior with the independent invariant verifier.

    This verifies behavioral equivalence to the proposed form. Canonicality
    itself is supplied by the chronological construction in observable_signature.
    """
    transitions, observations, inputs = _validate(system, inputs, signature.modulus)
    if (signature.input_count, signature.output_count) != (inputs[0].shape[1], observations[0].shape[0]):
        return False
    if not signature.phases or len(transitions)%len(signature.phases):
        return False
    for phase, value in enumerate(inputs):
        form = signature.phases[phase%len(signature.phases)]
        if form.dimension:
            reduced = LinearCycle((form.transition,), (form.observation,))
            initial = form.injection
        else:
            if form.injection or form.observation != ((),)*signature.output_count:
                return False
            reduced = LinearCycle((np.zeros((1, 1), dtype=np.int64),),
                                  (np.zeros((signature.output_count, 1), dtype=np.int64),))
            initial = np.zeros((1, signature.input_count), dtype=np.int64)
        try:
            proof = certify_periodic(system, reduced, value, initial, modulus=signature.modulus, source_phase=phase)
            if not verify_invariant(system, reduced, value, initial, proof, modulus=signature.modulus, source_phase=phase):
                return False
        except (ValueError, TypeError):
            return False
    return True
