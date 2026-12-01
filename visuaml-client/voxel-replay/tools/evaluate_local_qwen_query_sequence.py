"""Test whether sequential GPT-2 query protection transfers to Qwen."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_gpt2_query_sequence import evaluate

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-query-sequence.json"
)
ARMS = ("free", "generic", "refreshed")


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate("qwen", ARMS)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced sequential query protection in Qwen.")
    for key, arms in result["orders"].items():
        for arm, stages in arms.items():
            print(
                key,
                arm,
                {t: s["loss"] for t, s in stages[-1]["held_out_tasks"].items()},
                stages[-1]["unrelated"]["mean_full_vocab_kl"],
                flush=True,
            )


if __name__ == "__main__":
    main()
