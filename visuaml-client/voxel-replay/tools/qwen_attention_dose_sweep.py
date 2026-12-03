"""Measure selective cache writes at matched doses on fresh Qwen prompts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_attention_write_transfer import cache_delta, unchanged
from qwen_donor_free_attention import GOAL, measure, readouts, synthesis_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


DOSES = (5, 15, 30, 46)
CASES = (("Austria", "brass key", "quiet dawn"), ("Belgium", "linen coat", "river boat"),
         ("Kenya", "cedar box", "crystal lamp"), ("Peru", "ivory cup", "paper crown"),
         ("Egypt", "velvet bag", "painted bowl"), ("India", "wool scarf", "iron gate"),
         ("Cuba", "marble desk", "candle light"), ("Malta", "plum tree", "sugar cube"))
DISTRACTOR = "\nThe kettle cooled on the stove. Someone folded a map by the door."


def unit(values):
    magnitude = float(np.linalg.norm(values))
    if not np.isfinite(magnitude) or magnitude <= 1e-8:
        raise ValueError("A dose sweep requires a nonzero finite direction.")
    return values / magnitude


def run(args):
    raw = args.footprint.read_bytes()
    old = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if old["checkpoint"] != args.checkpoint.name or old["tokenizer_sha256"] != tokenizer:
        raise ValueError("Checkpoint or tokenizer changed.")
    sites = tuple(Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                  for x in old["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    width = exp.model.config.text_config.head_dim
    if width != old["head_width"]:
        raise ValueError("Frozen attention footprint changed width.")
    rng = np.random.default_rng(810297)
    receipt = {"source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "doses": DOSES,
               "footprint_sha256": sha256(raw).hexdigest(), "checkpoint": args.checkpoint.name,
               "tokenizer_sha256": tokenizer, "device": args.device, "rows": []}

    for subject, original, requested in CASES:
        row = {"subject": subject, "original": original, "requested": requested}
        case = prepare(exp, subject, original, requested, DISTRACTOR)
        receipt["rows"].append(row)
        if case is None:
            row["excluded"] = "tokenization"
            continue
        row["prefix"] = case[0][0]
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        row["clean"] = readouts(exp, base, case)
        if not unchanged(row["clean"], case[2][0]):
            row["excluded"] = "recipient_behavior"
            continue
        shape = (len(records), width)
        start = perf_counter()
        scores, jacobian = measure(exp, base, records, case, np.zeros(shape, dtype=np.float32), True)
        step, _ = bounded_step(jacobian[:2], scores[:2], jacobian[2:], np.zeros(2), GOAL, max(DOSES))
        edit = unit(step.reshape(shape))
        row["solver_seconds"] = perf_counter() - start
        row["initial_margins"] = scores.tolist()
        row["arms"] = {}

        @torch.no_grad()
        def sweep(direction):
            return {str(dose): readouts(exp, synthesis_cache(
                base, records, case[-1], torch.as_tensor(dose * direction, device=exp.device)), case)
                    for dose in DOSES}

        row["arms"]["donor_free"] = sweep(edit)
        row["arms"]["random"] = sweep(unit(rng.normal(size=shape).astype(np.float32)))
        # The donor is only evaluated after the donor-free direction and all of its doses are scored.
        with torch.no_grad():
            updated = exp.prefill(case[1][1])
            difference = cache_delta(base, updated, records, case[-1]).cpu().numpy()
            row["full_donor_norm"] = float(np.linalg.norm(difference))
            row["rebuild"] = readouts(exp, updated, case)
            row["full_donor"] = readouts(exp, synthesis_cache(
                base, records, case[-1], torch.as_tensor(difference, device=exp.device)), case)
        row["arms"]["donor"] = sweep(unit(difference))
        temporary = args.output.with_suffix(".next.json")
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
        temporary.replace(args.output)
        print(subject, {arm: [d for d, probes in results.items() if all(p["exact"] for p in probes.values())]
                        for arm, results in row["arms"].items()}, flush=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("footprint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", default="cuda")
    run(cli.parse_args())
