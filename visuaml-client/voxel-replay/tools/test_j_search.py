"""Focused contract checks for the J-phase search and sealed evaluation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluate_j_search import digest, evaluate, search
from j_search_tasks import Task, held_out


class BudgetSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_deadline_has_no_eligible_checkpoint(self):
        with TemporaryDirectory() as path:
            task = Task("source", 19002)
            row = search(Path(path), task, "static", {"static": 0}, 0, perf_counter())
            self.assertIsNone(row["checkpoint"])
            self.assertEqual(evaluate(Path(path), row, task, None)["primary"], 0)

    def test_search_capability_excludes_target_and_reloads_checkpoint(self):
        with TemporaryDirectory() as path:
            task = Task("source", 19002)
            with patch(
                "evaluate_j_search.held_out",
                side_effect=AssertionError("sealed split read"),
            ):
                row = search(
                    Path(path), task, "static", {"static": 0}, 0.45, perf_counter()
                )
            saved = row["checkpoint"]
            self.assertIsNotNone(saved)
            self.assertLessEqual(saved["seconds"], row["cap"])
            target = held_out("source", 19002)
            result = evaluate(Path(path), row, task, target)
            self.assertTrue(0 <= result["primary"] <= 1)
            (Path(path) / saved["path"]).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                evaluate(Path(path), row, task, target)

    def test_previous_selection_against_fixed_design(self):
        path = (
            Path(__file__).resolve().parents[1] / "evidence/local-i6-confirmation.json"
        )
        receipt = json.loads(path.read_text(encoding="utf8"))
        fixed = [
            result["final"]["long"]["authorized_exact"]
            for design, result in zip(
                receipt["plan"]["records"], receipt["results"], strict=True
            )
            if design["arm"] == "modular"
            and design["aligned"]
            and not design["slot_local"]
        ]
        self.assertEqual(len(fixed), 4)
        self.assertAlmostEqual(float(np.mean(fixed)), 0.51230311, places=7)
        self.assertGreater(
            float(np.mean(fixed)),
            receipt["selection"]["motif"]["mean_authorized_exact"],
        )
        self.assertEqual(len(digest(path)), 64)


if __name__ == "__main__":
    unittest.main()
