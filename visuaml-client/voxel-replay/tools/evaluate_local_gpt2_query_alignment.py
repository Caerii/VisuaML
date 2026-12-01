"""Select GPT-2 calibration prompts for the update about to be fitted."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_gpt2_query_coverage import OUT as COVERAGE, evaluate

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-gpt2-query-alignment.json"
)
ARMS = ("original", "diverse", "initial-step", "pilot-step")


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate(ARMS, directional=True)
    prior = json.loads(COVERAGE.read_bytes())
    for key, arms in result["orders"].items():
        for control in ("original", "diverse"):
            for actual, saved in zip(
                arms[control], prior["orders"][key][control], strict=True
            ):
                assert all(actual[k] == v for k, v in saved.items())
    result["format"] = "visuaml-local-gpt2-query-alignment-v1"
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced update-aligned selection in both GPT-2 task orders.")
    for key, arms in result["orders"].items():
        for arm, stages in arms.items():
            print(key, arm, stages[-1]["held_out_margin_movement_rms"], flush=True)


if __name__ == "__main__":
    main()
