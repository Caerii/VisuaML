import struct
import unittest

from probe_bonsai_memory import patch, row_spans


def sample(cell_bytes):
    # 2 recurrent layers, 2 heads, 2x2 float matrices per head.
    header = struct.pack("<IiIiIII", 0xAF143CD8, 0, 1, 7, 0, 0, 3)
    conv = struct.pack("<iQ", 0, 12) + bytes([cell_bytes]) * 12
    matrix = struct.pack("<iQ", 0, 32) + bytes([cell_bytes]) * 32
    return bytearray(header + conv * 2 + matrix * 2)


class PrismStateTest(unittest.TestCase):
    def test_only_requested_matrix_head_changes(self):
        recipient, donor = sample(5), sample(9)
        conv, matrices, step = row_spans(recipient, [0, 2], 3, 2, 2)
        result = patch(recipient, donor, matrices, step, [(2, 1)])
        start = matrices[2][0] + step
        self.assertEqual(result[:start], recipient[:start])
        self.assertEqual(result[start:start + step], donor[start:start + step])
        self.assertEqual(result[start + step:], recipient[start + step:])
        self.assertEqual(result[slice(*conv[2])], recipient[slice(*conv[2])])

    def test_rejects_extra_or_truncated_rows(self):
        snapshot = sample(5)
        for unexpected in (snapshot[:-1], snapshot + b"\x00"):
            with self.assertRaises(ValueError):
                row_spans(unexpected, [0, 2], 3, 2, 2)

    def test_rejects_unrecognized_layout(self):
        snapshot = sample(5)
        struct.pack_into("<I", snapshot, 20, 2)
        with self.assertRaises(ValueError):
            row_spans(snapshot, [0, 2], 3, 2, 2)

    def test_refuses_out_of_range_head(self):
        snapshot = sample(5)
        _, matrices, step = row_spans(snapshot, [0, 2], 3, 2, 2)
        with self.assertRaises(ValueError):
            patch(snapshot, sample(9), matrices, step, [(2, 2)])
        with self.assertRaises(ValueError):
            patch(snapshot, sample(9), matrices, step, [(2, -1)])


if __name__ == "__main__":
    unittest.main()
