"""Compare one- and two-target-token fits in the same transferred write space."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen_crossed_answer import condition, greedy_reads, obtain_bases, paired_alignment, patch, refine
from measure_qwen_basis_overlap import overlap
from trace_qwen_memory_edit import Experiment


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.receipt.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Ablation needs the same checkpoint and tokenizer.")
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    for row in prior["results"]:
        if not row.get("measurements"):
            continue
        entity, old, new = (row[name] for name in ("entity", "old", "new"))
        fixtures = [condition(exp, prior["wordings"], entity, old, new, archive)
                    for archive in (old, row["distinct_archive"])]
        if not paired_alignment(fixtures):
            raise RuntimeError(f"Crossed-answer alignment changed for {entity}.")
        layers = prior["layers"]
        bases, cap, scales = obtain_bases(exp, layers, fixtures)
        np.testing.assert_allclose(scales, row["donor_norms"], atol=1e-10, rtol=0.)
        result = {"entity": entity, "overlap": overlap(*bases)}
        if "distinct" in row["measurements"]:
            case = fixtures[1]
            base = exp.prefill(case["prefixes"][0])
            window = case["window"]
            original = cache_matrix(base, layers, window).cpu().double()
            left, right, _ = bases[0]
            original_arms = row["measurements"]["distinct"]["candidates"]
            center = np.asarray(original_arms["crossed_reconstruction"]["coordinates"])
            full = original_arms["crossed_whole_answer"]

            def cache_for(points):
                writes = [cap * (left @ torch.as_tensor(x, dtype=left.dtype).reshape(2, 2) @ right)
                          for x in points]
                return patch(exp, base, original, layers, window, writes)

            fits, seconds = refine(exp, cache_for, case, center, ("first_token",))
            first = fits["first_token"]
            for key in ("linear_center", "jacobian"):
                np.testing.assert_allclose(first[key], full[key], atol=1e-10, rtol=0.)
            reads = greedy_reads(exp, cache_for([first["coordinates"]]), case, case["new"])
            result.update(first=first, reads=reads, first_exact=all(read["exact"] for read in reads.values()),
                          whole_exact=full["exact"], seconds=seconds)
        rows.append(result)
        print(entity, result.get("first_exact"), result.get("whole_exact"), flush=True)
    return {"checkpoint": prior["checkpoint"], "device": str(exp.device),
            "source_sha256": sha256(raw).hexdigest(), "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
