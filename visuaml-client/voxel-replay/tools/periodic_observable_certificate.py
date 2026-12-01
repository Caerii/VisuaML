"""Certify exact observable equivalence for periodic linear tensor programs."""

from dataclasses import dataclass
from math import isqrt, lcm

import numpy as np


@dataclass(frozen=True)
class LinearCycle:
    """At each phase, observe the current state before advancing it."""

    transitions: tuple[np.ndarray, ...]
    observations: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Invariant:
    """Columns of basis span one closed, output-invisible subspace."""

    basis: tuple[tuple[int, ...], ...]
    starts: tuple[tuple[int, ...], ...]
    advance: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Divergence:
    step: int
    input_column: int
    output_coordinate: int
    source: int
    target: int


@dataclass(frozen=True)
class PeriodicCertificate:
    period: int
    state_dimension: int
    checked_cycles: int
    invariant: Invariant | None = None
    divergence: Divergence | None = None

    @property
    def equivalent(self):
        return self.invariant is not None


def _field_matrix(values, modulus):
    matrix = np.asarray(values)
    if matrix.ndim != 2 or (matrix.size and matrix.dtype.kind not in "iu"):
        raise ValueError("expected a two-dimensional integer matrix")
    return (matrix % modulus).astype(np.int64)


def _cycle(system, modulus):
    transitions = tuple(_field_matrix(matrix, modulus) for matrix in system.transitions)
    observations = tuple(_field_matrix(matrix, modulus) for matrix in system.observations)
    if not transitions or len(transitions) != len(observations):
        raise ValueError("a cycle requires a transition and an observation for each phase")
    state_width = transitions[0].shape[0]
    output_width = observations[0].shape[0]
    if not state_width or not output_width:
        raise ValueError("state and observation widths must both be positive")
    if any(matrix.shape != (state_width, state_width) for matrix in transitions):
        raise ValueError("all phase transitions must have one common square shape")
    if any(matrix.shape != (output_width, state_width) for matrix in observations):
        raise ValueError("all phase observations must have one common rectangular shape")
    return transitions, observations


def _comparison_problem(source, target, source_inputs, target_inputs, modulus, source_phase, target_phase):
    if not isinstance(modulus, int) or not 2 <= modulus <= 65521 or any(
        modulus % divisor == 0 for divisor in range(2, isqrt(modulus)+1)
    ):
        raise ValueError("modulus must be a prime in [2, 65521]")
    source_steps, source_reads = _cycle(source, modulus)
    target_steps, target_reads = _cycle(target, modulus)
    source_width, target_width = source_steps[0].shape[0], target_steps[0].shape[0]
    output_width = source_reads[0].shape[0]
    if target_reads[0].shape[0] != output_width:
        raise ValueError("source and target must expose the same observation width")
    left = _field_matrix(source_inputs, modulus)
    right = _field_matrix(target_inputs, modulus)
    if not left.shape[1] or left.shape != (source_width, right.shape[1]) or right.shape[0] != target_width:
        raise ValueError("provide matching nonempty columns of source and target input states")
    period = lcm(len(source_steps), len(target_steps))
    source_prefix = np.eye(source_width, dtype=np.int64)
    target_prefix = np.eye(target_width, dtype=np.int64)
    block_reads = []
    for delta in range(period):
        a = (source_phase+delta) % len(source_steps)
        b = (target_phase+delta) % len(target_steps)
        block_reads.append(np.column_stack((source_reads[a] @ source_prefix % modulus,
                                            -target_reads[b] @ target_prefix % modulus)))
        source_prefix = source_steps[a] @ source_prefix % modulus
        target_prefix = target_steps[b] @ target_prefix % modulus
    monodromy = np.zeros((source_width+target_width, source_width+target_width), dtype=np.int64)
    monodromy[:source_width, :source_width] = source_prefix
    monodromy[source_width:, source_width:] = target_prefix
    return np.vstack((left, right)), monodromy, np.vstack(block_reads), period, output_width


class _FieldBasis:
    """Incremental column reduction over the prime field."""

    def __init__(self, modulus):
        self.modulus = modulus
        self.columns = []
        self.echelon = []

    def reduce(self, vector):
        residual = vector.copy()
        coefficients = np.zeros(len(self.columns), dtype=np.int64)
        for pivot, column, coordinates in self.echelon:
            weight = residual[pivot]
            residual = (residual-weight*column) % self.modulus
            coefficients[:len(coordinates)] = (
                coefficients[:len(coordinates)]+weight*coordinates
            ) % self.modulus
        return residual, coefficients

    def add(self, original):
        residual, coordinates = self.reduce(original)
        nonzero = np.flatnonzero(residual)
        if not len(nonzero):
            return
        pivot = int(nonzero[0])
        inverse = pow(int(residual[pivot]), -1, self.modulus)
        self.columns.append(original.copy())
        self.echelon.append((pivot, residual*inverse % self.modulus,
                             np.append(-coordinates, 1)*inverse % self.modulus))


def _integer_rows(matrix):
    return tuple(tuple(map(int, row)) for row in matrix)


def certify_periodic(source, target, source_inputs, target_inputs, *,
                     modulus=17, source_phase=0, target_phase=0):
    """Prove equivalence for all shared input coefficients or return a witness.

    Each input matrix column is a paired source and target initialization.
    Output at step zero is included. Native periods and initial phases may
    differ. All arithmetic is exact in the named prime field.
    """
    initial, cycle, read, period, output_width = _comparison_problem(
        source, target, source_inputs, target_inputs, modulus, source_phase, target_phase
    )
    dimension = len(cycle)
    source_width = np.asarray(source_inputs).shape[0]
    frontier = initial
    basis = _FieldBasis(modulus)
    for cycle_index in range(dimension+1):
        mismatch = np.argwhere((read @ frontier) % modulus)
        if len(mismatch):
            row, column = map(int, mismatch[0])
            witness = Divergence(
                cycle_index*period + row//output_width,
                column, row % output_width,
                int(read[row, :source_width] @ frontier[:source_width, column]) % modulus,
                -int(read[row, source_width:] @ frontier[source_width:, column]) % modulus,
            )
            return PeriodicCertificate(period, dimension, cycle_index+1, divergence=witness)

        previous_rank = len(basis.columns)
        for column in frontier.T:
            basis.add(column)
        if len(basis.columns) == previous_rank:
            span = np.column_stack(basis.columns) if basis.columns else np.empty((dimension, 0), dtype=np.int64)
            input_coordinates = np.empty((previous_rank, initial.shape[1]), dtype=np.int64)
            advance_coordinates = np.empty((previous_rank, previous_rank), dtype=np.int64)
            for matrix, values in ((input_coordinates, initial), (advance_coordinates, cycle @ span % modulus)):
                for j, vector in enumerate(values.T):
                    residual, coordinates = basis.reduce(vector)
                    if np.any(residual):
                        raise RuntimeError("closed span construction lost a reachable direction")
                    matrix[:, j] = coordinates
            proof = Invariant(_integer_rows(span), _integer_rows(input_coordinates), _integer_rows(advance_coordinates))
            return PeriodicCertificate(period, dimension, cycle_index+1, invariant=proof)
        frontier = cycle @ frontier % modulus
    raise RuntimeError("reachable span exceeded the joint state dimension")


def verify_invariant(source, target, source_inputs, target_inputs, certificate, *,
                     modulus=17, source_phase=0, target_phase=0):
    """Check only three finite identities, without repeating orbit exploration."""
    initial, cycle, read, period, _ = _comparison_problem(
        source, target, source_inputs, target_inputs, modulus, source_phase, target_phase
    )
    proof = certificate.invariant
    if proof is None or certificate.divergence is not None:
        return False
    if (certificate.period, certificate.state_dimension) != (period, len(cycle)):
        return False
    try:
        # Empty matrices use their role to supply the otherwise absent width.
        basis = _field_matrix(proof.basis, modulus)
        rank = basis.shape[1]
        inputs = _field_matrix(proof.starts, modulus) if rank else np.empty((0, initial.shape[1]), dtype=np.int64)
        advances = _field_matrix(proof.advance, modulus) if rank else np.empty((0, 0), dtype=np.int64)
        if rank == 0 and (proof.starts or proof.advance):
            return False
    except (ValueError, TypeError):
        return False
    return (
        basis.shape[0] == len(cycle)
        and inputs.shape == (rank, initial.shape[1])
        and advances.shape == (rank, rank)
        and not np.any((basis @ inputs-initial) % modulus)
        and not np.any((cycle @ basis-basis @ advances) % modulus)
        and not np.any((read @ basis) % modulus)
    )

def verify_divergence(source, target, source_inputs, target_inputs, certificate, *,
                      modulus=17, source_phase=0, target_phase=0):
    """Check a concrete mismatch by jumping to its cycle and reading one output."""
    initial, cycle, read, period, output_width = _comparison_problem(
        source, target, source_inputs, target_inputs, modulus, source_phase, target_phase
    )
    witness = certificate.divergence
    if witness is None or certificate.invariant is not None:
        return False
    if (certificate.period, certificate.state_dimension) != (period, len(cycle)):
        return False
    if not (0 <= witness.step and 0 <= witness.input_column < initial.shape[1]
            and 0 <= witness.output_coordinate < output_width):
        return False
    exponent, offset = divmod(witness.step, period)
    frontier = initial[:, witness.input_column]
    while exponent:
        if exponent & 1:
            frontier = cycle @ frontier % modulus
        exponent >>= 1
        if exponent:
            cycle = cycle @ cycle % modulus
    row = offset*output_width+witness.output_coordinate
    width = np.asarray(source_inputs).shape[0]
    left = int(read[row, :width] @ frontier[:width]) % modulus
    right = -int(read[row, width:] @ frontier[width:]) % modulus
    return left != right and (left, right) == (witness.source, witness.target)
