"""Instantiate a semantic memory object on newly screened, answer-free requests."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_attention_write_transfer import context
from qwen_donor_free_attention import readouts
from qwen_memory_object import Request, authorized_patch, compile_objects
from qwen_reversible_attention import DISTRACTOR, solve_recipient
from qwen_typed_attention_transfer import CacheSession, composition, output_adapter, train_output_adapter
from trace_qwen_memory_edit import Experiment


# Candidate order and the two-request execution budget are fixed before any edit.
SCREEN = (
    ("", "clay bowl", "\nThe carts crossed the courtyard. A bell rang at the gate."),
    ("Warehouse record.\n", "paper hat", "\nThe early train had already left the station."),
    ("", "clay bowl", "\nA clock ticked in the hall. The last visitor had left."),
    ("Stock log.\n", "paper hat", "\nA letter had arrived that morning."),
    ("", "paper hat", "\nThe hall was quiet. Someone locked the office."),
    ("Registry note.\n", "clay bowl", "\nThe freight truck stopped at the gate."),
    ("", "clay bowl", "\nTwo sparrows landed near the stone wall."),
    ("Evening report.\n", "paper hat", "\nThe library door closed early that night."),
)
BUDGET_PER_ENTITY = 2


def digest(data):
    return sha256(data).hexdigest()


def scored(exp, cache, case, memory, archive):
    return {"reads": readouts(exp, cache, case), "derived": composition(exp, cache, case, memory.value, archive)}


def instantiate(exp, memory, case, base, records, expected_tokenizer):
    span = case[-1]
    start = perf_counter()
    session = CacheSession(exp, base, records, case, memory.checkpoint)
    request = Request(memory.entity, memory.field, memory.revision, memory.checkpoint, expected_tokenizer,
                      memory.footprint, case[0][0], tuple(case[1][0]),
                      tuple(exp.ids(" " + memory.placeholder)), case)
    shape = len(records), session.target.width
    values, _, trajectory = solve_recipient(exp, base, records, case, np.zeros(shape, dtype=np.float32))
    patch = authorized_patch(memory, request, session.target, values)
    result = session.apply(patch)
    result.update(total_seconds=perf_counter() - start, trace=trajectory, patch_sha256=digest(patch.values))
    return result, session.cache


def run(args):
    raw = args.footprint.read_bytes()
    config = json.loads(raw)
    tokenizer = digest((args.checkpoint / "tokenizer.json").read_bytes())
    if tokenizer != config["tokenizer_sha256"] or args.checkpoint.name != config["checkpoint"]:
        raise ValueError("Native model differs from the memory object checkpoint.")
    objects = compile_objects(args.footprint, args.teaching, args.sweep, args.factorial)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    sites = tuple(Site(v["layer"], v["head"], v["region"], tuple(v["fields"]))
                  for v in config["selected_before_pruning"])
    records = code_records(sites)
    prior = json.loads(args.sweep.read_bytes())
    old = {r["subject"]: r["original"] for r in prior["rows"] if r.get("committed")}
    result = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer, "screen": SCREEN,
              "budget_per_entity": BUDGET_PER_ENTITY, "rows": []}
    ready = []
    # Screen the entire request set before a single native candidate is optimized.
    with torch.no_grad():
        for memory in objects:
            selected = 0
            for i, (header, archive, text) in enumerate(SCREEN):
                row = {"entity": memory.entity, "object": memory.object_id, "candidate": i}
                result["rows"].append(row)
                prepared = context(exp, (memory.entity, archive, memory.placeholder, memory.value), header, text)
                if prepared is None:
                    row["screen"] = "tokenization"
                    continue
                case, _ = prepared
                row["prefix"] = case[0][0]
                if old[memory.entity] in row["prefix"] or memory.value in row["prefix"]:
                    raise ValueError("Fresh request contains a notebook answer.")
                base = exp.prefill(case[1][0])
                row["clean"] = readouts(exp, base, case)
                if row["clean"]["notebook"]["exact"] or not all(row["clean"][p]["exact"] for p in memory.protects):
                    row["screen"] = "protected_baseline"
                    continue
                if selected >= BUDGET_PER_ENTITY:
                    row["screen"] = "eligible_outside_budget"
                    continue
                selected += 1
                row["screen"] = "selected"
                ready.append((row, memory, case, archive))

    adapters = {}
    result["adapter_fit_seconds"] = {}
    for row, memory, case, archive in ready:
        if memory.entity not in adapters:
            origin = prepare(exp, memory.entity, old[memory.entity], memory.value, DISTRACTOR)
            start = perf_counter()
            with torch.no_grad():
                adapters[memory.entity] = train_output_adapter(exp, exp.prefill(origin[1][0]), origin)
            result["adapter_fit_seconds"][memory.entity] = perf_counter() - start
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        semantic, active = instantiate(exp, memory, case, base, records, tokenizer)
        row["semantic"] = semantic
        row["semantic"]["derived"] = composition(exp, active, case, memory.value, archive)
        with torch.no_grad():
            start = perf_counter()
            row["rebuild"] = scored(exp, exp.prefill(case[1][1]), case, memory, archive)
            row["rebuild"]["seconds"] = perf_counter() - start
            start = perf_counter()
            text = case[0][0] + f"\nThe verified notebook record is {memory.value}."
            row["retrieval"] = scored(exp, exp.prefill(exp.ids(text)), case, memory, archive)
            row["retrieval"]["seconds"] = perf_counter() - start
        start = perf_counter()
        with output_adapter(exp, adapters[memory.entity]):
            row["output_adapter"] = scored(exp, base, case, memory, archive)
            row["output_adapter"]["seconds"] = perf_counter() - start
        row["symbolic"] = {"notebook": memory.value, "derived": memory.value.split()[0] + " " + archive.split()[-1]}
        checkpoint = args.output.with_suffix(".next.json")
        checkpoint.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        checkpoint.replace(args.output)
        print(memory.entity, row["candidate"], semantic["committed"], flush=True)
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "teaching", "sweep", "factorial", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
