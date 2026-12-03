"""Separate stored and context-recomputed key/value records at matched block norms."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_attention_write_transfer import cache_delta, context, timed
from qwen_cache_address_followup import W_CONTEXTS
from qwen_donor_free_attention import readouts
from qwen_portable_cache_address import rotate_records
from qwen_reversible_attention import DISTRACTOR, norm, solve_recipient
from qwen_typed_attention_transfer import CacheSession, as_patch, cache_rows, composition
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.snapshots import decode_snapshot, write_snapshot


NEW_CONTEXTS = (
    ("new_plain", "", "cedar box", "\nThe window was open. Someone switched on the light."),
    ("new_shift", "Morning warehouse record.\n", "blue glass", "\nThe truck waited by the gate."),
)
BLANK = "blank entry"


def blocks(records):
    return tuple(np.asarray([r.fields == (field,) for r in records]) for field in ("keys", "values"))


def match_blocks(source, reference, masks):
    result = np.zeros_like(reference)
    norms = []
    for mask in masks:
        wanted = norm(reference[mask])
        actual = norm(source[mask])
        if wanted > 1e-8 and actual <= 1e-8:
            raise ValueError("A nonzero reference block has no corresponding source direction.")
        if wanted > 1e-8:
            result[mask] = source[mask] * (wanted / actual)
        norms.append(norm(result[mask]))
    return result, norms


def factorial(stored, recomputed, masks):
    aligned, _ = match_blocks(stored, recomputed, masks)
    keys, values = masks
    return {
        "stored_key_stored_value": aligned,
        "stored_key_recomputed_value": np.where(keys[:, None], aligned, recomputed),
        "recomputed_key_stored_value": np.where(values[:, None], aligned, recomputed),
        "recomputed_key_recomputed_value": recomputed,
    }


def evaluate(exp, base, records, case, patch, subject, archive, requested, *, derive=False):
    session = CacheSession(exp, base, records, case, exp.checkpoint_id)
    result = session.apply(as_patch(session.target, patch))
    if derive:
        result["derived"] = composition(exp, session.cache, case, requested, archive)
    return result


def solve_context(exp, item, records, angles, info, cohort, rng, teachers):
    subject, old, requested = item["fixture"]
    label, header, archive, distractor = info
    row = {"subject": subject, "context": label, "cohort": cohort}
    spec = context(exp, (subject, archive, BLANK, requested), header, distractor)
    if spec is None:
        return {**row, "excluded": "tokenization"}
    case, _ = spec
    if old in case[0][0] or requested in case[0][0]:
        raise ValueError("A fresh recipient leaks one of the notebook codes.")
    shift = case[-1]["first"].start - item["case"][-1]["first"].start
    row.update(prefix=case[0][0], offset=shift, target_tokens=case[2][1], archive=archive)
    with torch.no_grad():
        base = exp.prefill(case[1][0])
    row["clean"] = readouts(exp, base, case)
    if row["clean"]["notebook"]["exact"] or not all(row["clean"][k]["exact"] for k in ("archive", "country")):
        return {**row, "excluded": "fresh_context_baseline"}

    native = np.stack([x.detach().float().cpu().numpy() for x in cache_rows(base, records, case[-1])])
    stored = rotate_records(item["values"], records, angles, shift) - native
    start = perf_counter()
    new, first, trace = solve_recipient(exp, base, records, case, np.zeros_like(native))
    row["recompute_seconds"] = perf_counter() - start
    row["trajectory"] = trace
    masks = blocks(records)
    row["matched_norms"] = [norm(new[mask]) for mask in masks]
    row["arms"] = {}
    candidates = factorial(stored, new, masks)
    candidates["matched_random"] = match_blocks(rng.normal(size=new.shape).astype(np.float32), new, masks)[0]
    if first is not None:
        candidates["matched_fixed"] = match_blocks(first, new, masks)[0]
    for name, values in candidates.items():
        row["arms"][name] = evaluate(exp, base, records, case, values, subject, archive, requested,
                                     derive=name == "recomputed_key_recomputed_value")
    pure = row["arms"]["recomputed_key_recomputed_value"]
    row["linking_total_online_seconds"] = row["recompute_seconds"] + pure["seconds"]

    # The corrected text only gets a forward pass after the donor-free factorial is scored.
    with torch.no_grad():
        start = perf_counter()
        rebuilt = exp.prefill(case[1][1])
        goal = cache_delta(base, rebuilt, records, case[-1]).cpu().numpy()
        row["arms"]["rebuild"] = {"reads": readouts(exp, rebuilt, case), "seconds": perf_counter() - start}
        row["arms"]["rebuild"]["derived"] = composition(exp, rebuilt, case, requested, archive)
        ref = match_blocks(goal, new, masks)[0]
        row["arms"]["matched_corrected_context_records"] = evaluate(
            exp, base, records, case, ref, subject, archive, requested)
        joined = case[0][0] + f"\nVerified notebook record: {requested}."
        row["arms"]["retrieval"] = timed(exp, lambda: readouts(exp, exp.prefill(exp.ids(joined)), case))
    row["symbolic_lookup"] = requested
    # Store the target-conditioned proposal together with both successes and rejections.
    # An exact joint read is the teacher verification label.
    file = teachers / f"{subject.lower()}-{label}.vms"
    tensors = {"recipient": native, "delta": new, "target_ids": np.asarray(case[2][1], dtype=np.int32),
               "archive_ids": np.asarray(case[2][0], dtype=np.int32), "country_ids": np.asarray(case[3], dtype=np.int32),
               "joint_verified": np.asarray([pure["committed"]], dtype=np.bool_)}
    if first is not None:
        tensors["first_direction"] = first
    bound_id = sha256(json.dumps([exp.tokenizer_id, subject, label, case[1][0]]).encode()).hexdigest()
    size = write_snapshot(file, tensors, checkpoint_id=exp.checkpoint_id, tokenizer_id=bound_id, request_version=1)
    row["teacher"] = {"bytes": size, "sha256": sha256(file.read_bytes()).hexdigest(),
                      "prefix_binding": bound_id, "success": pure["committed"]}
    return row


def run(args):
    raw = args.footprint.read_bytes()
    f = json.loads(raw)
    sweep = json.loads(args.sweep.read_bytes())
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if f["tokenizer_sha256"] != tokenizer or f["checkpoint"] != args.checkpoint.name:
        raise ValueError("Local checkpoint differs from editing footprint.")
    if sweep["footprint_sha256"] != sha256(raw).hexdigest():
        raise ValueError("Source sweep used a different footprint.")
    teaching = json.loads(args.teaching.read_bytes())
    sites = tuple(Site(v["layer"], v["head"], v["region"], tuple(v["fields"])) for v in f["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    exp.checkpoint_id, exp.tokenizer_id = args.checkpoint.name, tokenizer
    angles = exp.model.model.language_model.rotary_emb.inv_freq.float().cpu().numpy()
    cases = {row["subject"]: row for row in sweep["rows"]}
    rng = np.random.default_rng(18691)
    result = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
              "footprint_sha256": sha256(raw).hexdigest(), "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "cohort_definitions": {"previous": W_CONTEXTS, "prospective": NEW_CONTEXTS}, "rows": []}
    for teacher in teaching["rows"]:
        subject = teacher["subject"]
        example = cases[subject]
        fixture = subject, example["original"], example["requested"]
        primary = prepare(exp, *fixture, DISTRACTOR)
        blob = (args.sparse / f"{subject.lower()}.vms").read_bytes()
        if sha256(blob).hexdigest() != teacher["snapshot_sha256"]:
            raise ValueError("Source edit failed its artifact digest.")
        payload, _ = decode_snapshot(blob, checkpoint_id=exp.checkpoint_id, tokenizer_id=tokenizer, request_version=1)
        item = {"fixture": fixture, "case": primary, "values": payload["materialized"]}
        for group, contexts in (("previous", W_CONTEXTS), ("prospective", NEW_CONTEXTS)):
            for info in contexts:
                row = solve_context(exp, item, records, angles, info, group, rng, args.teachers)
                result["rows"].append(row)
                temporary = args.output.with_suffix(".next.json")
                temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
                temporary.replace(args.output)
                print(subject, info[0], row.get("excluded", {k: all(v["exact"] for v in a["reads"].values())
                      for k, a in row.get("arms", {}).items()}), flush=True)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "sweep", "teaching", "sparse", "teachers", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.teachers.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
