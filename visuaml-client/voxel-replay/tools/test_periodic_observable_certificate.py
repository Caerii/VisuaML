from dataclasses import replace
import unittest

import numpy as np

from periodic_observable_certificate import (
    LinearCycle, certify_periodic, verify_divergence, verify_invariant,
)


def direct_trace(system, initial, steps, modulus=17, phase=0):
    """Use the original phase-by-phase model, without lifting it into cycles."""
    state = initial.copy()
    records = []
    for relative in range(steps):
        index = (phase+relative) % len(system.transitions)
        records.append(system.observations[index] @ state % modulus)
        state = system.transitions[index] @ state % modulus
    return np.stack(records)


class PeriodicCertificateTests(unittest.TestCase):
    def test_independent_width_and_phase_schedule(self):
        small = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        stretch = np.diag([2, 3, 4])
        read = np.array([[1, 0, 0], [0, 1, 0]])
        left = LinearCycle((small, stretch), (read, read))
        inverse = np.eye(5, dtype=np.int64)[[2, 0, 4, 1, 3]]
        change = inverse.T
        hidden_read = np.column_stack((read, np.zeros((2, 2), dtype=np.int64))) @ inverse
        lifted = []
        for index, transform in enumerate((stretch, small)*3):
            block = np.zeros((5, 5), dtype=np.int64)
            block[:3, :3] = transform
            block[3:, :] = np.arange(10).reshape(2, 5)+index
            lifted.append(change @ block @ inverse % 17)
        right = LinearCycle(tuple(lifted), (hidden_read,)*6)
        paired_left = np.eye(3, dtype=np.int64)
        paired_right = change @ np.vstack((paired_left, np.array([[3, 1, 2], [0, 4, 1]])))
        proof = certify_periodic(left, right, paired_left, paired_right, target_phase=1)
        self.assertTrue(proof.equivalent)
        self.assertEqual(proof.period, 6)
        self.assertEqual(proof.state_dimension, 8)
        self.assertLessEqual(proof.checked_cycles, 9)
        self.assertTrue(verify_invariant(left, right, paired_left, paired_right, proof, target_phase=1))
        directions = np.array([[1, 2], [4, 9], [13, 15]])
        np.testing.assert_array_equal(
            direct_trace(left, paired_left @ directions, 97),
            direct_trace(right, paired_right @ directions, 97, phase=1),
        )
        wrong_phase = certify_periodic(left, right, paired_left, paired_right)
        self.assertEqual(wrong_phase.divergence.step, 1)
        modified = [list(row) for row in proof.invariant.basis]
        modified[0][0] += 1
        tampered = replace(proof, invariant=replace(proof.invariant, basis=modified))
        self.assertFalse(verify_invariant(left, right, paired_left, paired_right, tampered, target_phase=1))

    def test_late_divergence_after_twenty_four_equal_steps(self):
        n = 13
        left = LinearCycle((np.eye(1, dtype=int),), (np.zeros((1, 1), dtype=int),))
        read = np.eye(n, dtype=int)[[-1]]
        right = LinearCycle((np.eye(n, dtype=int), np.eye(n, k=-1, dtype=int)), (read, read))
        left_input = np.array([[0, 0]])
        right_input = np.column_stack((np.zeros(n, dtype=int), np.eye(n, dtype=int)[:, 0]))
        proof = certify_periodic(left, right, left_input, right_input)
        self.assertFalse(proof.equivalent)
        self.assertEqual(proof.period, 2)
        witness = proof.divergence
        self.assertEqual((witness.step, witness.input_column, witness.output_coordinate), (24, 1, 0))
        self.assertEqual((witness.source, witness.target), (0, 1))
        a = direct_trace(left, left_input, 25)
        b = direct_trace(right, right_input, 25)
        np.testing.assert_array_equal(a[:24], b[:24])
        self.assertNotEqual(a[24, 0, 1], b[24, 0, 1])
        self.assertFalse(verify_invariant(left, right, left_input, right_input, proof))
        self.assertTrue(verify_divergence(left, right, left_input, right_input, proof))
        tampered = replace(proof, divergence=replace(witness, step=23))
        self.assertFalse(verify_divergence(left, right, left_input, right_input, tampered))

    def test_zero_input_and_exact_arithmetic_for_replay_field(self):
        negative_observation = np.array([[-1, 0], [0, 1]])
        system = LinearCycle((np.array([[65520, 0], [1, 3]]),), (negative_observation,))
        input_state = np.zeros((2, 2), dtype=np.int64)
        proof = certify_periodic(system, system, input_state, input_state, modulus=65521)
        self.assertEqual(proof.checked_cycles, 1)
        self.assertTrue(verify_invariant(system, system, input_state, input_state, proof, modulus=65521))
        self.assertEqual(proof.invariant.basis, ((), (), (), ()))
        nonzero = np.array([[23, 1], [0, 3]])
        proof = certify_periodic(system, system, nonzero, nonzero, modulus=65521)
        self.assertTrue(verify_invariant(system, system, nonzero, nonzero, proof, modulus=65521))

    def test_reports_step_zero_in_characteristic_two(self):
        left = LinearCycle((np.eye(1, dtype=int),), (np.ones((1, 1), dtype=int),))
        right = LinearCycle((np.eye(1, dtype=int),), (np.zeros((1, 1), dtype=int),))
        inputs = np.ones((1, 1), dtype=int)
        result = certify_periodic(left, right, inputs, inputs, modulus=2)
        self.assertEqual((result.divergence.step, result.divergence.source, result.divergence.target), (0, 1, 0))

    def test_matches_independent_reference_across_phase_schedules(self):
        rng = np.random.default_rng(30993)
        for index in range(40):
            left_width, right_width = 2+index%4, 2+(index+1)%4
            left_period, right_period = index%3+1, (index+1)%4+1
            left_phase, right_phase = index%7, index%5

            def sample(width, period):
                return LinearCycle(tuple(rng.integers(0, 17, (width, width)) for _ in range(period)),
                                   tuple(rng.integers(0, 17, (1, width)) for _ in range(period)))

            a, b = sample(left_width, left_period), sample(right_width, right_period)
            left = rng.integers(0, 17, (left_width, 3))
            right = rng.integers(0, 17, (right_width, 3))
            # Invertible transforms are unnecessary. Include degenerate joint orbits.
            if index%3 == 0:
                left = np.zeros_like(left)
            proof = certify_periodic(a, b, left, right, source_phase=left_phase, target_phase=right_phase)
            horizon = proof.period*(proof.state_dimension+1)
            differences = np.argwhere(direct_trace(a, left, horizon, phase=left_phase) !=
                                      direct_trace(b, right, horizon, phase=right_phase))
            if not len(differences):
                self.assertTrue(verify_invariant(a, b, left, right, proof,
                                                 source_phase=left_phase, target_phase=right_phase))
            else:
                t, i, k = differences[0]
                self.assertEqual((proof.divergence.step, proof.divergence.output_coordinate,
                                  proof.divergence.input_column), (t, i, k))
                self.assertTrue(verify_divergence(a, b, left, right, proof,
                                                 source_phase=left_phase, target_phase=right_phase))

    def test_rejects_invalid_field_and_shapes(self):
        system = LinearCycle((np.eye(1, dtype=int),), (np.array([[2]]),))
        with self.assertRaisesRegex(ValueError, "prime"):
            certify_periodic(system, system, [[1]], [[1]], modulus=4)
        with self.assertRaisesRegex(ValueError, "matching"):
            certify_periodic(system, system, [[1]], [[1, 2]])
        with self.assertRaisesRegex(ValueError, "integer"):
            certify_periodic(system, system, [[.1]], [[1]])
        with self.assertRaisesRegex(ValueError, "each phase"):
            certify_periodic(system, LinearCycle((np.array([[1]]),), ()), [[1]], [[1]])


if __name__ == "__main__":
    unittest.main()
