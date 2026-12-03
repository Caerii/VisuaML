"""Follow the two sources of divergence into native Qwen recurrent heads."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from qwen_attention_code_edit import NOTEBOOK
from qwen_cache_address_followup import load_version
from qwen_fast_weight_lab import FROZEN_HEADS, operands, trace
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import update
from visuaml.fast_weights.edit_composition import DeltaTape, paired_read_shifts
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


HEADS = FROZEN_HEADS[:5]


def recorded(rows):
    return DeltaTape(*operands(rows), rows[0]["pre"])


def replay(tape):
    """Use the existing one-step recurrence, independently of attribution."""
    state = tape.initial
    outputs = []
    for k, v, a, b, q in zip(tape.keys, tape.values, tape.retention, tape.strength,
                              tape.queries, strict=True):
        state = update(state, k, v, a, b)
        outputs.append(q @ state)
    return np.stack(outputs)


def compare(clean, changed):
    base, other = recorded(clean), recorded(changed)
    split = paired_read_shifts(base, other)
    a, b = replay(base), replay(other)
    np.testing.assert_allclose(sum(split.values()), b - a, rtol=1e-9, atol=1e-10)
    native_a, native_b = (np.stack([step["read"] for step in tape]) for tape in (clean, changed))
    errors = (float(np.max(np.abs(a - native_a))), float(np.max(np.abs(b - native_b))))
    scale = max(float(np.max(np.abs(native_a))), float(np.max(np.abs(native_b))))
    if max(errors) > .02 * scale + 1e-5:
        raise ValueError("The aligned replay differs from the native BF16 head read.")
    return {"steps": len(a), "replay_max_abs_error": max(errors),
            "native_final_l2": float(np.linalg.norm(native_b[-1] - native_a[-1])),
            "replayed_final_l2": float(np.linalg.norm((b - a)[-1])),
            "final_component_l2": {term: float(np.linalg.norm(values[-1]))
                                   for term, values in split.items()}}


def stats(rows):
    totals = {}
    for condition in ("cache_given_clean_text", "feedback_given_edit"):
        selected = [head[condition] for row in rows for head in row["heads"]]
        totals[condition] = {
            "head_comparisons": len(selected),
            "peak_native_replay_error": max(r["replay_max_abs_error"] for r in selected),
            "rms_final_difference": float(np.sqrt(np.mean([r["replayed_final_l2"] ** 2 for r in selected]))),
            "rms_final_component": {
                term: float(np.sqrt(np.mean([r["final_component_l2"][term] ** 2 for r in selected])))
                for term in selected[0]["final_component_l2"]
            },
        }
    return totals


@torch.no_grad()
def run(args):
    generated_raw = args.generated.read_bytes()
    generated = json.loads(generated_raw)
    receipt_raw = args.receipt.read_bytes()
    receipt = json.loads(receipt_raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer, sha256(receipt_raw).hexdigest()) != (
            generated["checkpoint"], generated["tokenizer_sha256"], generated["input_sha256"]["receipt"]):
        raise ValueError("Generation receipt, cache versions, and Qwen checkpoint identities differ.")
    exp = Experiment(args.checkpoint, args.device)
    confirm = exp.ids(NOTEBOOK)
    rows = []
    for case in receipt["rows"]:
        clean = load_version(args, exp, case, tokenizer, 0)
        edited = load_version(args, exp, case, tokenizer, 1)
        for row in generated["rows"]:
            if row["subject"] != case["subject"]:
                continue
            cue = exp.ids(generated["cues"][row["cue"]])
            a, b = (row["bridges"][name]["tokens"] for name in ("clean", "edited"))
            n = min(len(a), len(b))
            ca = trace(exp, clean, cue + a[:n] + confirm, HEADS)
            ea = trace(exp, edited, cue + a[:n] + confirm, HEADS)
            eb = trace(exp, edited, cue + b[:n] + confirm, HEADS) if a[:n] != b[:n] else ea
            heads = [{"layer": l, "head": h,
                      "cache_given_clean_text": compare(ca[l, h], ea[l, h]),
                      "feedback_given_edit": compare(ea[l, h], eb[l, h])} for l, h in HEADS]
            rows.append({"subject": row["subject"], "cue": row["cue"], "aligned_bridge_tokens": n,
                         "bridge_tokens_differ": a[:n] != b[:n], "heads": heads})
            print(row["subject"], row["cue"], flush=True)
    totals = stats(rows)
    artifact_sha = sha256(generated_raw).hexdigest()
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"qwen_delta.{name}", "motif", title,
                              tags=("qwen", "recurrent_delta", "generated_feedback", name),
                              evidence={"checkpoint": args.checkpoint.name, "generation_sha256": artifact_sha,
                                        "scope": "recurrent kernel read on aligned realized operands",
                                        "measurements": result})
        for name, title, result in (
            ("cache_given_clean_text", "Memory edit with continuation held fixed", totals["cache_given_clean_text"]),
            ("feedback_given_edit", "Generated continuation with edited cache held fixed",
             totals["feedback_given_edit"]))
    ])
    return {"generation_sha256": artifact_sha, "checkpoint": args.checkpoint.name,
            "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "rows": rows, "totals": totals, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "receipt", "registry", "generated", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
