"""Regression checks for the cheap task-level switch."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

import torch

from evaluate_k_switch import LatestRead, read_probe, run_policy
from j_search_tasks import RecallModel, SEQUENCE_CONFIGS, Task


class MotifSwitchTest(unittest.TestCase):
    def test_rewrites_alone_do_not_trigger_switch(self):
        x = torch.tensor([1, 40, 2, 41, 3, 42, 4, 43, 1, 44, 2, 45, 1, 2, 3, 4])
        x = x.repeat(64, 1)
        first = torch.full_like(x, -100)
        first[:, -4:] = torch.tensor([40, 41, 42, 43])
        last = first.clone()
        last[:, -4:-2] = torch.tensor([44, 45])
        original = read_probe((x, first), 6)
        latest = read_probe((x, last), 6)
        self.assertEqual(original["conflicting_queries"], latest["conflicting_queries"])
        self.assertFalse(original["switch"])
        self.assertTrue(latest["switch"])
        self.assertEqual(latest["predicted_gain"], 0.5)
        self.assertEqual(original["predicted_gain"], -0.5)

    def test_overrun_has_no_in_budget_checkpoint(self):
        torch.set_num_threads(1)
        task = Task("source", 66017)
        task.slots = 4
        with TemporaryDirectory() as directory:
            row = run_policy(Path(directory), task, "motif", 3, 0.0, perf_counter())
        self.assertIsNotNone(row["probe"])
        self.assertFalse(row["probe"]["switch"])
        self.assertIsNone(row["checkpoint"])

    def test_probe_selects_challenger_without_training_candidates(self):
        x = torch.tensor([1, 40, 2, 41, 3, 42, 4, 43, 1, 44, 2, 45, 1, 2, 3, 4])
        y = torch.tensor([-100] * 12 + [44, 45, 42, 43])
        task = type(
            "TaskView", (), {"dev": (x.repeat(64, 1), y.repeat(64, 1)), "slots": 6}
        )()
        with patch("evaluate_k_switch.search", return_value={}) as search:
            row = run_policy(Path("unused"), task, "motif", 3, 1.0, perf_counter())
        self.assertTrue(row["probe"]["switch"])
        self.assertEqual(
            search.call_args.args[2:4], ("static", {"static": len(SEQUENCE_CONFIGS)})
        )

    def test_unique_writes_preserve_model(self):
        torch.set_num_threads(1)
        default = SEQUENCE_CONFIGS.index(("attention", 40, True))
        model = RecallModel(*SEQUENCE_CONFIGS[default])
        challenger = LatestRead(default, 4)
        challenger.load_state_dict(model.state_dict())
        x = torch.tensor([[1, 40, 2, 41, 3, 42, 4, 43, 1, 2, 3, 4]])
        torch.testing.assert_close(model(x)[0], challenger(x)[0])
        self.assertFalse(
            read_probe((x, torch.tensor([[-100] * 8 + [40, 41, 42, 43]])), 4)["switch"]
        )


if __name__ == "__main__":
    unittest.main()
