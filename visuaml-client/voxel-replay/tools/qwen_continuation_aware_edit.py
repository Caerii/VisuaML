"""Optimize one donor-free edit for an immediate read and a delayed read together."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_cache_address_followup import DELAY, load_version
from qwen_donor_free_attention import measure, readouts
from qwen_reversible_attention import DISTRACTOR, norm, search, selected_cache
from trace_qwen_memory_edit import Experiment


def with_delay(case, sequence):
    return (*case[:4], tuple(sequence + query for query in case[4]), case[-1])


def solve(exp, cache, records, immediate, one_token, shape):
    targets = (immediate, one_token)

    def all_scores(values, gradient):
        results = [measure(exp, cache, records, c, values, gradient) for c in targets]
        stacked = np.stack([result[0] for result in results])
        active = np.argmin(stacked, axis=0)
        weakest = stacked[active, np.arange(stacked.shape[1])]
        return weakest, active, results

    def probe(values):
        scores, _, _ = all_scores(values, False)
        safe = bool(np.all(scores[2:] >= 0))
        if safe and np.any(scores[2:] == 0):
            candidate = selected_cache(exp, cache, records, immediate, values)
            safe = all(readouts(exp, candidate, case)[key]["exact"] for case in targets
                       for key in ("archive", "country"))
        return scores, safe

    def jacobian(values):
        _, active, results = all_scores(values, True)
        return np.stack([results[which][1][row] for row, which in enumerate(active)])

    return search(np.zeros(shape, dtype=np.float32), probe, jacobian)


def run(args):
    report = json.loads(args.receipt.read_bytes())
    sweep = json.loads(args.sweep.read_bytes())
    raw = args.footprint.read_bytes()
    if sha256(raw).hexdigest() != sweep["footprint_sha256"]:
        raise ValueError("Continuation edit footprint changed.")
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (report["checkpoint"], report["tokenizer_sha256"]):
        raise ValueError("Continuation edit checkpoint changed.")
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    cases = {row["subject"]: row for row in sweep["rows"]}
    sites = json.loads(raw)["selected_before_pruning"]
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"])) for r in sites))
    shape = (len(records), exp.model.config.text_config.head_dim)
    delay = exp.ids(DELAY)
    results = []
    for row in report["rows"]:
        who = row["subject"]
        meta = cases[who]
        immediate = prepare(exp, who, meta["original"], meta["requested"], DISTRACTOR)
        with torch.no_grad():
            clean = load_version(args, exp, row, tokenizer, 0)
            previous = load_version(args, exp, row, tokenizer, 1)
        started = perf_counter()
        edit, _, trace = solve(exp, clean, records, immediate, with_delay(immediate, delay[:1]), shape)
        elapsed = perf_counter() - started
        with torch.no_grad():
            candidate = selected_cache(exp, clean, records, immediate, edit)
            probes = {}
            for label, sample in (("direct", []), ("one_token", delay[:1]), ("two_tokens", delay[:2]),
                                  ("four_tokens", delay[:4]), ("full_followup", delay),
                                  ("different_followup", exp.ids("\nThe desk sent a short follow-up."))):
                case = with_delay(immediate, sample)
                probes[label] = {"previous": readouts(exp, previous, case),
                                 "jointly_optimized": readouts(exp, candidate, case)}
        results.append({"key": who, "norm": norm(edit), "optimizer_seconds": elapsed,
                        "trace": trace, "probes": probes})
        print(who, {name: all(p["exact"] for p in values["jointly_optimized"].values())
                    for name, values in probes.items()}, flush=True)
    return {"checkpoint": args.checkpoint.name, "training_delays": [0, 1], "rows": results}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "registry", "footprint", "sweep", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
