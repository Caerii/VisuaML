"""Compare cheap, prompt-specific value guards under native greedy decoding."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_guard_bank as bank_bench
import bench_qwen_guard_refinement as refinement
from visuaml.fast_weights import delta_read_program, value_guard_geometry
from visuaml.fast_weights.value_guard_geometry import FixedValueProjection, max_guarded_value_projection


PROMPTS = (
    "The surveyor returned to the field with a new tripod and a roll of flags. He walked the boundary line "
    "toward the edge of the orchard and stopped beside an old fence where the ground began to slope downward.",
    "A violinist borrowed a stand for the afternoon rehearsal. She set the score on its shelf, checked the "
    "tuning against the piano, and asked the conductor where she should enter after the long rest in the score.",
    "The shop kept its small orders in brown envelopes near the door. A clerk counted the envelopes before "
    "closing, wrote the number beside the date in a register, and moved the packages to the bottom shelf.",
    "To remove a stuck lid from a glass jar, first dry the jar and the lid with a clean towel. Grip the lid "
    "through the towel and turn it slowly, keeping the rest of the jar steady on a level counter.",
    "Eli put the two nearly identical bicycle keys on separate hooks. He labelled one with the color of the "
    "frame and left the other unmarked until he could check which lock opened in the courtyard.",
    "The training booklet described two routes through the station. The first route passed the ticket office "
    "while the second followed a set of blue signs. Both ended near the staircase on the south side.",
    "The greenhouse staff set a shallow tray of new seedlings by the window. A visitor wrote the date on "
    "a wooden marker, filled the watering can at the sink, and counted the empty spaces in the tray.",
    "A traveler packed a spare sweater and a guidebook for his first overnight train. At the station he "
    "looked at the departure board, compared its platform number with the ticket, and walked toward the stairs.",
)
DOSE, STEPS, HEAD = bank_bench.DOSE, bank_bench.STEPS, bank_bench.HEAD
RIVALS = 2
WEIGHT_FLOOR = .25


@torch.no_grad()
def screen(replay, tokenizer):
    """Lock two tight-margin and two wide-margin prompts using clean logits only."""
    pool = []
    for i, text in enumerate(PROMPTS):
        ids = bank_bench.prompt_ids(tokenizer, text)
        first = replay.logits(ids)[0, -1]
        continuation = torch.cat((ids, first.argmax().reshape(1, 1)), dim=1)
        logits = replay.logits(continuation)[0, -2:]
        top = torch.topk(logits, 2, dim=-1).values
        margins = (top[:, 0] - top[:, 1]).double().numpy()
        pool.append({"prompt": i, "ids": ids[0].tolist(), "clean_margins": margins.tolist()})
    ordered = sorted(pool, key=lambda row: min(row["clean_margins"]))
    return pool, [(row, "tight") for row in ordered[:2]] + [(row, "wide") for row in ordered[-2:]]


def derivatives(replay, ids, next_token, key):
    sequence = torch.cat((ids, next_token.reshape(1, 1)), dim=1)
    start = perf_counter()
    logits = replay.logits(sequence, gradient=True)[0, -2:]
    forward_seconds = perf_counter() - start
    rivals = torch.topk(logits.detach(), 1 + RIVALS, dim=-1).indices
    scores = refinement.margins(logits, rivals).flatten()
    predicted = scores.detach().double().numpy()
    tight_step = int(np.argmin(predicted.reshape(2, RIVALS)[:, 0]))
    weights = 1. / np.maximum(predicted, WEIGHT_FLOOR)
    weights /= weights.sum()
    grads, durations = [], []
    for score in scores:
        start = perf_counter()
        row = torch.autograd.grad(score, replay.leaf, retain_graph=True)[0].detach().double().numpy()
        durations.append(perf_counter() - start)
        grads.append(row)
    start = perf_counter()
    loss = scores @ torch.as_tensor(weights, dtype=scores.dtype)
    aggregate = torch.autograd.grad(loss, replay.leaf)[0].detach().double().numpy()
    aggregate_seconds = perf_counter() - start
    program = bank_bench.read_program(replay.operands)
    rows = program.pullback_edit_value(np.stack(grads), key)
    combined = program.pullback_edit_value(aggregate, key)
    gap = float(np.max(np.abs(combined - weights @ rows)))
    if gap > 1e-5:
        raise AssertionError("One weighted backward pass did not match the summed margin derivatives.")
    timings = {"differentiable_forward_seconds": forward_seconds, "row_backward_seconds": durations,
               "aggregate_backward_seconds": aggregate_seconds, "aggregate_linearity_error": gap}
    return rows, combined, tight_step, rivals.tolist(), predicted.tolist(), weights.tolist(), timings


def evaluate(replay, reference, bank, eos, case, stratum):
    ids = torch.tensor([case["ids"]], dtype=torch.long)
    clean, program = replay.prefill_read(ids)
    key = bank_bench.address(program)
    value, preference = np.asarray(reference["reference_value"]), np.asarray(reference["value_preference"])
    cosine = .99 * min(.95, max_guarded_value_projection(value, bank))
    gain = float((program.influence[-1] @ key) * cosine)
    entry = {"prompt": case["prompt"], "stratum": stratum, "planned_norm": DOSE,
             "target_cosine": cosine, "planned_target": gain}
    if gain < bank_bench.TARGET_MIN:
        return {"status": "insufficient_target_gain", **entry}
    surface = FixedValueProjection(value, cosine)
    guards, combined, tight_step, rivals, clean_scores, weights, timings = derivatives(replay, ids, clean.argmax(), key)
    axes = {"local": np.empty((0, len(value))), "frozen_bank": bank, "first_one_pass": guards[:1],
            "tight_one_pass": guards[tight_step * RIVALS:tight_step * RIVALS + 1],
            "weighted_one_pass": combined[None], "fresh_four": guards}
    directions, feasibility = {}, {}
    for name, rows in axes.items():
        feasible = max_guarded_value_projection(value, rows)
        feasibility[name] = feasible
        if cosine <= feasible:
            directions[name] = surface.guarded_direction(rows, preference)
    entry.update(tight_step=tight_step, rivals=rivals, clean_fit_scores=clean_scores, margin_weights=weights,
                 timings=timings, feasible_cosines=feasibility)
    names = ["sham", *directions]
    matrix = np.vstack((np.zeros_like(value), *directions.values()))
    if (not np.allclose(np.linalg.norm(matrix[1:], axis=1), 1., rtol=0., atol=1e-12)
            or not np.allclose(matrix[1:] @ value, cosine, rtol=0., atol=1e-12)):
        raise AssertionError("A proposed comparison changed the fixed target or budget.")
    edits = key[None, :, None] * matrix[:, None, :]
    stock_tokens, stock_logits, _, _ = replay.greedy(ids, native=True)
    tokens, free_logits, reads, doses = replay.greedy(ids.expand(len(names), -1), edits=edits)
    clean_tokens = tokens[0].tolist()
    control = bank_bench.greedy_receipt(stock_tokens[0].tolist(), clean_tokens, stock_logits[0], free_logits[0], eos)
    entry["stock_replay_control"] = control
    if eos in clean_tokens[:-1]:
        return {"status": "short_clean_generation", **entry}
    fixed = torch.cat((ids, tokens[0:1, :-1]), dim=1)
    forced = replay.forced(fixed.expand(len(names), -1), edits)
    rivals_idx = torch.tensor(rivals)
    arms = {}
    for i, name in enumerate(names[1:], start=1):
        observed = reads[i] - reads[0]
        expected = program.edit_shift(key[:, None], matrix[i, None, :])
        gap = float(np.max(np.abs(observed - expected)))
        actual_target = float(observed[-1] @ value)
        if gap > 5e-6 or abs(actual_target - gain) > 5e-6 or abs(doses[i] - DOSE) > 1e-5:
            raise AssertionError("The native edit failed its equal-target, equal-dose comparison.")
        forced_matches = (forced[i].argmax(-1) == forced[0].argmax(-1)).tolist()
        linear_margin_delta = guards @ matrix[i]
        native_margin_delta = refinement.margins(forced[i, :2], rivals_idx) - refinement.margins(forced[0, :2], rivals_idx)
        arms[name] = {"greedy": bank_bench.greedy_receipt(clean_tokens, tokens[i].tolist(), free_logits[0],
                                                        free_logits[i], eos),
                      "forced_tv": bank_bench.tv(forced[i], forced[0]).tolist(), "forced_same": forced_matches,
                      "passes_two_position_gate": all(forced_matches[:2]),
                      "predicted_margin_delta": linear_margin_delta.tolist(),
                      "actual_margin_delta": native_margin_delta.flatten().tolist(),
                      "target_scalar": actual_target, "dose": float(doses[i]), "max_read_error": gap,
                      "protected_read_peak": float(np.linalg.norm(observed[list(bank_bench.PROTECTED)], axis=-1).max())}
    return {"status": "audited", **entry, "clean_tokens": clean_tokens, "arms": arms}


def run(checkpoint, bank_path):
    torch.set_num_threads(2)
    bank_text = bank_path.read_text(encoding="utf-8")
    reference = json.loads(bank_text)
    if (reference["format"] != "visuaml-qwen-guard-bank-v1" or reference["revision"] != checkpoint.name
            or reference["layer"] != refinement.LAYER or reference["head"] != HEAD):
        raise ValueError("The frozen bank must match this checkpoint and edit site.")
    bank = np.asarray(reference["basis"], dtype=np.float64)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
    replay = bank_bench.BankReplay(model)
    rows = []
    try:
        pool, cases = screen(replay, tokenizer)
        print(checkpoint.name, "clean screen", [case["prompt"] for case, _ in cases], flush=True)
        for case, stratum in cases:
            row = evaluate(replay, reference, bank, tokenizer.eos_token_id, case, stratum)
            rows.append(row)
            print(checkpoint.name, case["prompt"], stratum, row["status"], flush=True)
    finally:
        replay.close()
    return {"format": "visuaml-qwen-one-pass-guards-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "layer": refinement.LAYER, "head": HEAD, "generate_steps": STEPS, "candidate_prompts": PROMPTS,
            "screen": pool, "rows": rows, "bank_lf_sha256": sha256(bank_text.encode("utf-8")).hexdigest(),
            "hashes": {Path(f).name: sha256(Path(f).read_bytes()).hexdigest() for f in
                       (__file__, bank_bench.__file__, refinement.__file__, delta_read_program.__file__,
                        value_guard_geometry.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint, args.bank)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
