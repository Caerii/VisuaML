"""Measure continuation delay and position rebasing on previously eligible contexts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_attention_write_transfer import timed
from qwen_donor_free_attention import readouts, synthesis_cache
from qwen_portable_cache_address import fresh_tests, registry_identity, rotate_records
from qwen_resume_registry_replay import direct_cache
from qwen_reversible_attention import DISTRACTOR
from qwen_typed_attention_transfer import cache_rows
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.snapshots import decode_snapshot


W_CONTEXTS = (
    ("same_offset", "", "clay bowl", "\nA cart rolled past the warehouse. The lights went out."),
    ("shifted_offset", "Warehouse log.\n", "paper hat", "\nThe morning train had already left the station."),
)
DELAY = "\nA separate request was entered just now."


def load_version(args, exp, row, tokenizer, revision):
    key = row["subject"]
    name = f"{sha256(key.encode()).hexdigest()[:16]}-{revision}.vms"
    raw = (args.registry / name).read_bytes()
    if sha256(raw).hexdigest() != row["versions"][str(revision)]["sha256"]:
        raise ValueError("Continuation registry snapshot changed.")
    arrays, _ = decode_snapshot(raw, **registry_identity(args.checkpoint.name, tokenizer, key, revision))
    return direct_cache(exp, arrays, row["teaching_length"])


def position_controls(exp, records, teach, clean, inv_freq):
    """Check rebasing against a native global shift on the identical source tokens."""
    prefix = torch.tensor([teach[1][0]], device=exp.device)
    observed = np.stack([x.float().cpu().numpy() for x in cache_rows(clean, records, teach[-1])])
    keys = [i for i, site in enumerate(records) if site.fields == ("keys",)]
    controls = []
    for shift in (4, 11):
        positions = torch.arange(prefix.shape[-1], device=exp.device).reshape(1, -1) + shift
        actual_cache = exp.model(input_ids=prefix, position_ids=positions, use_cache=True,
                                 logits_to_keep=1).past_key_values
        actual = np.stack([x.float().cpu().numpy() for x in cache_rows(actual_cache, records, teach[-1])])
        prediction = rotate_records(observed, records, inv_freq, shift)
        signals = actual[keys] - observed[keys]
        error = actual[keys] - prediction[keys]
        controls.append({"offset": shift, "key_shift_l2": float(np.linalg.norm(signals)),
                         "rebased_key_error_l2": float(np.linalg.norm(error)),
                         "relative_error": float(np.linalg.norm(error) / np.linalg.norm(signals))})
    return controls


@torch.no_grad()
def delay_tests(exp, records, teach, clean, edited, values):
    """Compare reusing the early edit with applying the same delta after the delay."""
    delay = exp.ids(DELAY)
    rebuilt = exp.prefill(teach[1][1])
    rows = []
    for n in sorted({0, 1, 2, 4, len(delay)}):
        sequence = delay[:n]

        def advance(cache):
            copy = exp.repeat_cache(cache, 1)
            return exp.replay(sequence, copy).past_key_values if sequence else copy

        def late():
            staged = synthesis_cache(advance(clean), records, teach[-1], values)
            return readouts(exp, staged, teach)

        rows.append({"intervening_tokens": n, "text": exp.tokenizer.decode(sequence),
                     "early": timed(exp, lambda: readouts(exp, advance(edited), teach)),
                     "late": timed(exp, late),
                     "clean": timed(exp, lambda: readouts(exp, advance(clean), teach)),
                     "rebuild": timed(exp, lambda: readouts(exp, advance(rebuilt), teach))})
    return rows


@torch.no_grad()
def run(args):
    prior = json.loads(args.receipt.read_bytes())
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Cache continuation checkpoint mismatch.")
    raw = args.footprint.read_bytes()
    footprint = json.loads(raw)
    sweep = json.loads(args.sweep.read_bytes())
    if sweep["footprint_sha256"] != sha256(raw).hexdigest():
        raise ValueError("Sparse footprint mismatch.")
    teaching = {row["subject"]: row for row in json.loads(args.teaching.read_bytes())["rows"]}
    cases = {row["subject"]: row for row in sweep["rows"]}
    records = code_records(tuple(Site(row["layer"], row["head"], row["region"], tuple(row["fields"]))
                                 for row in footprint["selected_before_pruning"]))
    exp = Experiment(args.checkpoint, args.device)
    exp.checkpoint_id = args.checkpoint.name
    inv_freq = exp.model.model.language_model.rotary_emb.inv_freq.float().cpu().numpy()
    result = []
    for row in prior["rows"]:
        key = row["subject"]
        case = cases[key]
        fixture = key, case["original"], case["requested"]
        teach = prepare(exp, *fixture, DISTRACTOR)
        clean = load_version(args, exp, row, tokenizer, 0)
        if args.position_only:
            result.append({"key": key, "position_controls": position_controls(exp, records, teach, clean, inv_freq)})
            print(key, flush=True)
            continue
        saved = (args.sparse / f"{key.lower()}.vms").read_bytes()
        if sha256(saved).hexdigest() != teaching[key]["snapshot_sha256"]:
            raise ValueError("Sparse teaching snapshot changed.")
        arrays, _ = decode_snapshot(saved, checkpoint_id=args.checkpoint.name, tokenizer_id=tokenizer,
                                    request_version=1)
        edited = load_version(args, exp, row, tokenizer, 1)
        values = torch.tensor(arrays["delta"], device=exp.device)
        item = {"fixture": fixture, "case": teach, **arrays}
        result.append({"key": key, "known_contexts": fresh_tests(exp, records, item, inv_freq, W_CONTEXTS),
                       "position_controls": position_controls(exp, records, teach, clean, inv_freq),
                       "continuation_delay": delay_tests(exp, records, teach, clean, edited, values)})
        print(key, flush=True)
    return {"checkpoint": args.checkpoint.name, "rotary_width": len(inv_freq)*2, "rows": result}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "registry", "footprint", "sweep", "teaching", "sparse", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--position-only", action="store_true")
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
