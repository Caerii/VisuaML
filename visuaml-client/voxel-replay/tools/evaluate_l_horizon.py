"""Freeze and run an independent longer-horizon payback confirmation."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torch import nn

from evaluate_j_search import digest, write
from evaluate_l_admission import (
    ADMISSION,
    ARMS,
    CAP,
    LABEL_PRICE,
    QUALITY,
    QUALITY_MARGIN,
    study,
)

SEEDS = tuple(272177 + 223 * i for i in range(8))
PATTERNS = (
    (
        "last",
        "conditional_sum",
        "count",
        "recent_max",
        "conditional_count",
        "sum",
        "unknown",
        "first",
    ),
    (
        "recent_max",
        "mixed",
        "conditional_sum",
        "first",
        "conditional_count",
        "last",
        "stack",
        "conditional_sum",
    ),
    (
        "queue",
        "conditional_sum",
        "last",
        "recent_max",
        "count",
        "conditional_count",
        "unknown",
        "recent_max",
    ),
    (
        "first",
        "recent_max",
        "conditional_count",
        "last",
        "conditional_sum",
        "sum",
        "mixed",
        "conditional_sum",
    ),
    (
        "conditional_count",
        "stack",
        "last",
        "conditional_sum",
        "recent_max",
        "min",
        "unknown",
        "recent_max",
    ),
    (
        "conditional_sum",
        "first",
        "recent_max",
        "mixed",
        "conditional_count",
        "count",
        "last",
        "conditional_sum",
    ),
)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("calibration", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = args.directory / "frozen.json"
    if plan.exists():
        raise FileExistsError(plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    calibration = json.loads(args.calibration.read_text(encoding="utf8"))
    local = args.directory / "calibration.json"
    local.write_bytes(args.calibration.read_bytes())
    code = Path(__file__).resolve().parent
    names = (
        "evaluate_l_horizon.py",
        "evaluate_l_admission.py",
        "evaluate_k_memory.py",
        "computational_motifs.py",
    )
    spec = {
        "seeds": SEEDS,
        "streams": {"long_recurring": [task for p in PATTERNS for task in p]},
        "policies": ARMS,
        "cap": CAP,
        "nominal_label_seconds": LABEL_PRICE,
        "quality_margin": QUALITY_MARGIN,
        "quality_target": QUALITY,
        "admission_panel": ADMISSION,
        "calibration_sha": digest(local),
        "torch": str(torch.__version__),
        "source": {name: digest(code / name) for name in names},
    }
    write(plan, spec)
    write(
        args.directory / "results.json",
        {"plan_sha": digest(plan), "rows": study(spec, calibration)},
    )


if __name__ == "__main__":
    main()
