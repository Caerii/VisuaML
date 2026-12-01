"""Separate template projection from relative support and test matched suffixes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_query_paraphrase_support import OUT as PRIOR, SUPPORT, evaluate
from evaluate_local_query_routing import MODELS

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-routing-relative-ablation.json"
)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    base = json.loads(SUPPORT.read_bytes())["models"]
    old = json.loads(PRIOR.read_bytes())["models"]
    models = {name: evaluate(name, base[name], ablation=True) for name in MODELS}
    for name, result in models.items():
        for key, stages in old[name]["orders"].items():
            for previous, rerun in zip(stages, result["orders"][key], strict=True):
                for arm, data in previous["arms"].items():
                    assert all(rerun["arms"][arm][k] == v for k, v in data.items())
    result = {"format": "visuaml-local-query-relative-ablation-v1", "models": models}
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the relative-support ablation and matched-suffix audit.")


if __name__ == "__main__":
    main()
