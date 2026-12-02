"""Check cold-start payback past 48 tasks without changing the admission rule."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torch import nn

from evaluate_j_search import digest, write
from evaluate_l_admission import study
from evaluate_l_horizon import PATTERNS

SEEDS = tuple(312113 + 227 * i for i in range(6))
ADDITIONAL = (
    (
        "count",
        "recent_max",
        "conditional_sum",
        "last",
        "mixed",
        "conditional_count",
        "first",
        "conditional_sum",
    ),
    (
        "conditional_count",
        "first",
        "recent_max",
        "sum",
        "conditional_sum",
        "last",
        "unknown",
        "recent_max",
    ),
    (
        "recent_max",
        "conditional_sum",
        "stack",
        "conditional_count",
        "first",
        "recent_max",
        "mixed",
        "conditional_sum",
    ),
)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("horizon", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    frozen = args.directory / "frozen.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    previous_path = args.horizon / "frozen.json"
    previous = json.loads(previous_path.read_text(encoding="utf8"))
    code = Path(__file__).resolve().parent
    for filename, checksum in previous["source"].items():
        if digest(code / filename) != checksum:
            raise ValueError(f"admission policy drifted: {filename}")
    calibration_path = args.horizon / "calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf8"))
    if digest(calibration_path) != previous["calibration_sha"]:
        raise ValueError("source calibration drifted")
    (args.directory / "calibration.json").write_bytes(calibration_path.read_bytes())
    spec = {
        **previous,
        "seeds": SEEDS,
        "streams": {
            "extended_recurring": [
                task for block in (*PATTERNS, *ADDITIONAL) for task in block
            ]
        },
        "prior_frozen_sha": digest(previous_path),
        "source": {**previous["source"], Path(__file__).name: digest(Path(__file__))},
        "purpose": "post-result extension with fixed policy on fresh seeds",
    }
    write(frozen, spec)
    write(
        args.directory / "results.json",
        {"plan_sha": digest(frozen), "rows": study(spec, calibration)},
    )


if __name__ == "__main__":
    main()
