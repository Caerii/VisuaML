"""Include direction acquisition in the fixed-direction comparator's wall time."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_attention_dose_sweep import unit
from qwen_donor_free_attention import GOAL, measure, readouts
from qwen_reversible_attention import DISTRACTOR, RADIUS, selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


def run(args):
    raw = args.footprint.read_bytes()
    footprint = json.loads(raw)
    prior = json.loads(args.sweep.read_bytes())
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if prior["footprint_sha256"] != sha256(raw).hexdigest() or (prior["checkpoint"], prior["tokenizer_sha256"]) != (
            args.checkpoint.name, tokenizer_hash):
        raise ValueError("The dose receipt belongs to a different footprint or checkpoint.")
    sites = tuple(Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                  for x in footprint["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    width = exp.model.config.text_config.head_dim
    rows = []
    for row in prior["rows"]:
        if "excluded" in row:
            continue
        case = prepare(exp, row["subject"], row["original"], row["requested"], DISTRACTOR)
        start = perf_counter()
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        if exp.device.type == "cuda":
            torch.cuda.synchronize(exp.device)
        prefetched = perf_counter()
        origin = np.zeros((len(records), width), dtype=np.float32)
        scores = measure(exp, base, records, case, origin, False)[0]
        jac = measure(exp, base, records, case, origin, True)[1]
        step, _ = bounded_step(jac[:2], scores[:2], jac[2:], np.zeros(2), GOAL, RADIUS)
        step = step.reshape(origin.shape).astype(np.float32)
        edit = (unit(step) * row["matched_dose"]).astype(np.float32) if row["matched_dose"] else origin
        acquired = perf_counter()
        reads = readouts(exp, selected_cache(exp, base, records, case, edit), case)
        done = perf_counter()
        if reads != row["fixed"]["reads"]:
            raise RuntimeError(f"Matched-dose fixed control drifted on {row['subject']}.")
        rows.append({"subject": row["subject"], "prefill_seconds": prefetched - start,
                     "acquisition_seconds": acquired - prefetched, "read_seconds": done - acquired,
                     "from_cached_prefix_seconds": done - prefetched, "cold_request_seconds": done - start})
        print(row["subject"], flush=True)
    return {"checkpoint": args.checkpoint.name, "device": args.device, "rows": rows}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("footprint", type=Path)
    p.add_argument("sweep", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
