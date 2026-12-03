"""Separate fact, template and distractor shifts for one frozen cache policy."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_selective_matrix_write import (
    TEST_CASES, TEST_DISTRACTOR, TRAIN_CASES, TRAIN_DISTRACTOR,
    candidate_plans, evaluate, policy_score,
)
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import prepare
from trace_qwen_memory_edit import Experiment


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the earlier selection run.")
    exp = Experiment(args.checkpoint, args.device)
    source_plans = candidate_plans(exp.recurrent)
    selected = prior["selected"]
    if prior["plans"] != json.loads(json.dumps(source_plans)):
        raise ValueError("Write plans have changed since the original selection.")
    names = tuple(dict.fromkeys(("old", "attention", "all_matrices", selected)))
    plans = {name: source_plans[name] for name in names}
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    queries = matched_queries(exp)
    results = []
    for cohort, cases in (("discovery", TRAIN_CASES), ("holdout", TEST_CASES)):
        cache = {}
        for (template, prepare_case), (distractor, text) in product(
            (("original", prepare), ("insertion", shifted_prepare)),
            (("discovery", TRAIN_DISTRACTOR), ("holdout", TEST_DISTRACTOR)),
        ):
            print(f"{cohort}/{template}/{distractor}", flush=True)
            rows = evaluate(exp, layers, queries, plans, cases, text, prepare_case, prefix_cache=cache)
            results.append({"cohort": cohort, "template": template, "distractor": distractor,
                            "scores": {name: policy_score(rows, name) for name in plans}, "rows": rows})
        cache.clear()
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__, "device": args.device,
            "selected": selected, "plans": plans, "cells": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
