"""CPU contract checks for the native protected state runner."""

import json
import re
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from prism_protected_memory import ARMS, CASES, HEAD, LAYERS, assemble, clean_addresses, run, view_matrix


class AppendingEngine:
    def __init__(self, path, records):
        self.path = path
        self.records = records

    def score(self, full, patch, tokens, candidates):
        assert patch is None and len(tokens) == 2
        with self.path.open("a", encoding="utf-8") as stream:
            for row in self.records:
                stream.write(json.dumps(row)+"\n")
        return 0., 0


class ProtectedNativeTests(unittest.TestCase):
    def test_effective_queries_pull_back_processed_and_raw_gate_operands(self):
        def reads(raw):
            g, beta = (-.24, .28)
            a, dt_bias = ([-.1], [.15])
            if raw:
                g, beta = a[0]*np.logaddexp(0., g+dt_bias[0]), 1/(1+np.exp(-beta))
            return np.exp(g), beta

        rows = []
        for raw in (True, False):
            for layer in LAYERS:
                row = {
                    "query_node": f"q_conv_predelta-{layer}", "head": HEAD, "raw_gates": raw,
                    "g": [-.24], "beta": [.28], "a": [-.1], "dt_bias": [.15],
                    "k": [.9, .1] if raw else [0, 1], "q": [.3, -.8] if raw else [.7, .4],
                }
                rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"capture.jsonl"
            path.write_text("Earlier bytes are outside the requested trace.\n", encoding="utf-8")
            engine = AppendingEngine(path, rows)
            values = clean_addresses(engine, b"", [1, 2], path, 2)
            direct = np.eye(2)
            for t, raw in enumerate((True, False)):
                decay, strength = reads(raw)
                key, query = np.asarray(rows[t*len(LAYERS)]["k"]), np.asarray(rows[t*len(LAYERS)]["q"])
                direct = decay*(np.eye(2)-strength*np.outer(key, key)) @ direct
                for layer in LAYERS:
                    np.testing.assert_allclose(values[layer][t], query @ direct/np.sqrt(2))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                clean_addresses(AppendingEngine(path, rows[:-1]), b"", [1, 2], path, 2)

    def test_edits_touch_only_selected_head_and_protect_guards(self):
        width = 4
        stride = 4*width**2
        size = (HEAD+2)*stride
        spans = {layer: (12+i*size, 12+(i+1)*size) for i, layer in enumerate(LAYERS)}
        recipient = bytearray([173])*12+bytearray(len(LAYERS)*size)
        donor = recipient.copy()
        targets = {}
        guards = {}
        for layer in LAYERS:
            view_matrix(recipient, spans[layer], stride, width)[:] = np.eye(width)/3
            view_matrix(donor, spans[layer], stride, width)[:] = np.arange(width**2).reshape(width, width)
            targets[layer] = np.array([[1, 0, 1, 0], [0, 1, 2, 0]], dtype=float)
            guards[layer] = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        protected, info = assemble(recipient, donor, spans, stride, width, targets, guards, 2, 3, "protected", None)
        control, random_info = assemble(recipient, donor, spans, stride, width, targets, guards, 2, 3,
                                        "random", np.random.default_rng(881))
        for target, random in zip(info, random_info, strict=True):
            self.assertLess(target["guard_read_change"], 1e-5)
            self.assertLess(target["target_error"], 1e-5)
            self.assertLess(random["guard_read_change"], 1e-5)
            self.assertAlmostEqual(target["norm"], random["norm"], places=5)
        self.assertNotEqual(protected, control)
        one, small = assemble(recipient, donor, spans, stride, width, targets, guards, 1, 1, "protected", None)
        self.assertEqual([row["layer"] for row in small], [LAYERS[0]])
        start = spans[LAYERS[0]][0]+HEAD*stride
        self.assertEqual(recipient[:start], one[:start])
        self.assertEqual(recipient[start+stride:], one[start+stride:])

    def test_fully_protected_space_records_zero_control_and_infeasibility(self):
        width = 2
        stride = 4*width**2
        size = stride*(HEAD+1)
        recipient, donor = bytearray(size), bytearray(size)
        span = (0, size)
        view_matrix(donor, span, stride, width)[:] = np.eye(width)
        layer = LAYERS[0]
        edited, info = assemble(recipient, donor, {layer: span}, stride, width, {layer: np.eye(width)},
                                {layer: np.eye(width)}, 2, 1, "random", np.random.default_rng(123))
        self.assertEqual(edited, recipient)
        self.assertEqual(info[0]["basis"]["edit_rank"], 0)
        self.assertFalse(info[0]["solve"]["exact"])
        self.assertEqual(info[0]["control_norm"], 0.)


    def test_complete_case_through_native_interface_mock(self):
        class Interface:
            def __init__(self, path):
                self.path = path
                self.vocab = {}
                self.prefills = 0

            def _layers(self):
                return 32

            def metadata(self, key):
                return {"general.architecture": "qwen35",
                        "qwen35.full_attention_interval": "4",
                        "qwen35.ssm.time_step_rank": str(HEAD+1),
                        "qwen35.ssm.state_size": "4"}[key]

            def ids(self, text):
                values = re.findall(r"\w+|[^\w\s]", text)
                return [self.vocab.setdefault(value, len(self.vocab)) for value in values]

            def prefill(self, tokens):
                self.path.touch()
                self.prefills += 1
                layout = struct.pack("<IiIiIII", 0xAF143CD8, 0, 1, 0, 0, 0, 32)
                for width in (1, (HEAD+1)*16):
                    for _ in range(24):
                        values = np.arange(width, dtype="<f4") * self.prefills / max(width, 1)
                        layout += struct.pack("<iQ", 0, 4*width) + values.tobytes()
                return self.prefills, bytearray(layout)

            def score(self, full, partial, tokens, candidates):
                if candidates == (0, 0):
                    with self.path.open("a", encoding="utf-8") as stream:
                        for pos in range(len(tokens)):
                            for layer in LAYERS:
                                row = {
                                    "query_node": f"q_conv_predelta-{layer}", "head": HEAD, "raw_gates": False,
                                    "g": [-.3], "beta": [.3], "k": [0, 0, 0, 1],
                                    "q": [1, .2*pos, .3*pos**2, 0],
                                }
                                stream.write(json.dumps(row)+"\n")
                return (-1., candidates[0]) if full == 1 else (1., candidates[1])

            def piece(self, token):
                return str(token)

            def recall(self, full, partial, suffix, expected):
                return {"tokens": expected, "text": "expected", "exact": True}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"mock.jsonl"
            with patch("prism_protected_memory.CASES", (CASES[0],)):
                row, = run(Interface(path), path)
            self.assertNotIn("excluded", row)
            self.assertEqual(row["clean"], row["identity"])
            self.assertTrue(row["intact_donor"]["hit"])
            self.assertEqual(list(row["arms"]), [f"{kind}:{rank}:{scope}" for kind, rank, scope in ARMS])


if __name__ == "__main__":
    unittest.main()
