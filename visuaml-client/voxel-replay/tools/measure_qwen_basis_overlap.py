"""Measure separable write-space overlap for the crossed-answer experiment."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen_crossed_answer import condition, obtain_bases, paired_alignment
from qualify_local_archive_transfer import CausalLM
from qualify_stable_archive_tail import stable_condition
from trace_qwen_memory_edit import Experiment


def overlap(first, second):
    """Compare orthonormal position and feature factors and their tensor product."""
    left_a, right_a, source_a = first
    left_b, right_b, source_b = second
    left_cross, right_cross = left_b.T @ left_a, right_a @ right_b.T
    positions = torch.linalg.svdvals(left_cross)
    features = torch.linalg.svdvals(right_cross)
    products = torch.outer(positions, features).flatten().sort(descending=True).values
    return {
        "position_cosines": positions.tolist(), "feature_cosines": features.tolist(),
        "write_cosines": products.tolist(),
        "direct_shared_retention": float((left_cross @ torch.as_tensor(source_a).reshape(2, 2)
                                          @ right_cross).norm()),
        "direct_distinct_retention": float((left_cross.T @ torch.as_tensor(source_b).reshape(2, 2)
                                            @ right_cross.T).norm()),
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    prior_bytes = args.receipt.read_bytes()
    prior = json.loads(prior_bytes)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (prior["checkpoint"], prior["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint differs from the crossed-answer run.")
    if "model_type" in prior:
        exp = CausalLM(args.checkpoint)
        exp.device = torch.device(args.device)
        exp.model.to(exp.device)
        prepare_condition = stable_condition
    else:
        exp = Experiment(args.checkpoint, args.device)
        prepare_condition = condition
    rows = []
    for row in prior["results"]:
        if not row.get("measurements"):
            continue
        entity, old, new = (row[name] for name in ("entity", "old", "new"))
        fixtures = [prepare_condition(exp, prior["wordings"], entity, old, new, archive)
                    for archive in (old, row["distinct_archive"])]
        if not paired_alignment(fixtures):
            raise RuntimeError(f"Crossed-answer alignment changed for {entity}.")
        bases, cap, donor_norms = obtain_bases(exp, prior["layers"], fixtures)
        torch.testing.assert_close(torch.tensor(donor_norms), torch.tensor(row["donor_norms"]), rtol=1e-6, atol=0.)
        rows.append(dict(entity=entity, norm_cap=cap, **overlap(*bases)))
        print(entity, flush=True)
    return {"checkpoint": prior["checkpoint"], "device": str(exp.device),
            "source_sha256": sha256(prior_bytes).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
