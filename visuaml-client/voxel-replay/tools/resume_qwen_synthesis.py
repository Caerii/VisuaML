
"""Continue an interrupted donor-free run from its verified case prefix."""
import argparse
import hashlib
import json
from time import sleep
from pathlib import Path

import numpy as np
import torch
import transformers

import qwen_donor_free_memory as original


def atomic_receipt(path, payload):
    temporary = path.with_suffix(".work.json")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05 * (attempt + 1))


def run(checkpoint, output, device):
    receipt = json.loads(output.read_text(encoding="utf8"))
    source = Path(original.__file__).read_bytes()
    normalized = source.replace(b"\r\n", b"\n")
    checkout_forms = (source, normalized, normalized.replace(b"\n", b"\r\n"))
    if receipt["source_sha256"] not in {hashlib.sha256(form).hexdigest() for form in checkout_forms}:
        raise ValueError("Source changed after the existing cases were measured.")
    if [torch.__version__, transformers.__version__, device] != receipt["environment"]:
        raise ValueError("Runtime changed since the existing cases were measured.")
    if checkpoint.name != receipt["checkpoint"]:
        raise ValueError("Checkpoint revision differs from the existing cases.")
    cases = list(original.fixtures())
    expected = json.loads(json.dumps([vars(case) for case in cases]))
    if expected != receipt["fixtures"]:
        raise ValueError("The receipt does not describe the complete frozen fixture list.")
    prior = receipt["rows"]
    if [row["id"] for row in prior] != [case.id for case in cases[:len(prior)]]:
        raise ValueError("The receipt is missing or reorders an earlier case.")
    if len(prior) == len(cases):
        return

    exp = original.Experiment(checkpoint, device)
    exp.model.requires_grad_(False)
    random = np.random.default_rng(46311)
    for row in prior:
        if "excluded" not in row:
            count = len(row["arms"]["clean"]["answers"])
            random.normal(size=len(original.FROZEN_HEADS) * count * exp.head_width)
    captured = {"existing": np.array([])} if output.with_suffix(".npz").exists() else {}
    receipt.setdefault("resume_checkpoints", []).append({"preserved_cases": len(prior)})
    for case in cases[len(prior):]:
        result = original.evaluate_case(exp, case, random, captured, include_oracles=True)
        prior.append(result)
        atomic_receipt(output, receipt)
        if captured and "existing" not in captured:
            np.savez_compressed(output.with_suffix(".npz"), **captured)
            captured = {"existing": np.array([])}
        print(case.id, result.get("excluded", "measured"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.checkpoint, args.receipt, args.device)
