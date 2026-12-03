"""Refresh the native attention edit direction while gating changes on protected recall."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import Site, code_records, prepare
from qwen_attention_dose_sweep import unit
from qwen_attention_write_transfer import cache_delta, timed, unchanged
from qwen_donor_free_attention import GOAL, measure, readouts, synthesis_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


CAP = 46.
RADIUS = 9.
ROUNDS = 6
FRACTIONS = (1., .5, .25)
CASES = (("Switzerland", "copper bell", "satin glove"), ("Serbia", "amber vase", "wooden wheel"),
         ("Spain", "linen bag", "moon stone"), ("Ghana", "iron spoon", "lemon cake"),
         ("Nepal", "rusty ring", "silk fan"), ("Turkey", "brown coat", "garden fork"),
         ("Vietnam", "oak bench", "green kite"), ("Thailand", "ivory lamp", "black pearl"))
DISTRACTOR = "\nA letter slipped beneath the door. Rain tapped the glass."


def norm(point):
    return float(np.linalg.norm(point))


def cap_point(point, cap):
    size = norm(point)
    if size > cap:
        point = point * (cap / size)
    return point.astype(np.float32, copy=False)


def objective(scores, target_count=2):
    return float(np.maximum(GOAL - scores[:target_count], 0).sum())


def search(origin, probe, jacobian, cap=CAP, radius=RADIUS, rounds=ROUNDS, *, target_count=2):
    """Backtrack on private candidates, leaving the last protected point intact."""
    point = origin.copy()
    scores, protected = probe(point)
    if not protected:
        raise ValueError("The original cache must pass the protected reads.")
    if not 0 < target_count < len(scores):
        raise ValueError("A search requires at least one target and guard margin.")
    initial_scores = scores.copy()
    history = []
    first_direction = None
    for i in range(rounds):
        if np.all(scores[:target_count] > 0):
            break
        jac = jacobian(point)
        step, residual = bounded_step(jac[:target_count], scores[:target_count], jac[target_count:],
                                      np.zeros(len(scores) - target_count), GOAL, radius)
        step = step.reshape(point.shape).astype(np.float32)
        if first_direction is None:
            first_direction = step.copy()
        row = {"round": i + 1, "linear_residual": residual, "trials": []}
        history.append(row)
        for scale in FRACTIONS:
            candidate = cap_point(point + scale * step, cap)
            if np.array_equal(candidate, point):
                break
            candidate_scores, safe = probe(candidate)
            won = safe and objective(candidate_scores, target_count) < objective(scores, target_count)
            row["trials"].append({"scale": scale, "norm": norm(candidate), "margins": candidate_scores.tolist(),
                                  "protected": safe, "accepted": won})
            if won:
                point, scores = candidate, candidate_scores
                break
        else:
            break
        if not row["trials"] or not row["trials"][-1]["accepted"]:
            break
    return point, first_direction, {"initial_margins": initial_scores.tolist(), "final_margins": scores.tolist(),
                                   "history": history}


def selected_cache(exp, original, records, case, values):
    width = exp.model.config.text_config.head_dim
    if values.dtype != np.float32 or values.shape != (len(records), width) or not np.isfinite(values).all():
        raise ValueError("A candidate must match the frozen record shape and contain finite float32 values.")
    return synthesis_cache(original, records, case[-1], torch.from_numpy(values).to(exp.device))


def solve_recipient(exp, base, records, case, origin):
    target_count = len(case[2][1])

    def probe(values):
        scores, _ = measure(exp, base, records, case, values, False)
        # A positive exact teacher-forced margin at every token certifies greedy recall.
        # If a protected token ties, verify the actual decoding tie-break.
        safe = bool(np.all(scores[target_count:] >= 0))
        if safe and np.any(scores[target_count:] == 0):
            reads = readouts(exp, selected_cache(exp, base, records, case, values), case)
            safe = all(reads[name]["exact"] for name in ("archive", "country"))
        return scores, safe

    def jac(values):
        return measure(exp, base, records, case, values, True)[1]

    return search(origin, probe, jac, target_count=target_count)


def run(args):
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (source["checkpoint"], source["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint or tokenizer changed.")
    sites = tuple(Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                  for x in source["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    width = exp.model.config.text_config.head_dim
    if width != source["head_width"]:
        raise ValueError("Frozen attention footprint changed width.")
    rng = np.random.default_rng(22611)
    result = {"source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "dose_cap": CAP,
              "step_radius": RADIUS, "max_rounds": ROUNDS, "device": args.device,
              "footprint_sha256": sha256(raw).hexdigest(), "checkpoint": args.checkpoint.name,
              "tokenizer_sha256": tokenizer, "rows": []}

    for subject, old, desired in CASES:
        row = {"subject": subject, "original": old, "requested": desired}
        result["rows"].append(row)
        case = prepare(exp, subject, old, desired, DISTRACTOR)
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
        zero = np.zeros((len(records), width), dtype=np.float32)
        start = perf_counter()
        edit, first, trace = solve_recipient(exp, base, records, case, zero)
        candidate = timed(exp, lambda: readouts(exp, selected_cache(exp, base, records, case, edit), case))
        row["adaptive"] = {"reads": candidate["reads"], "seconds": perf_counter() - start, "trace": trace}
        dose = norm(edit)
        row["matched_dose"] = dose
        row["committed"] = all(r["exact"] for r in candidate["reads"].values())
        # A failed final request leaves the original in force, even if intermediate copies improved.
        active = selected_cache(exp, base, records, case, edit) if row["committed"] else base
        row["active_reads"] = readouts(exp, active, case)
        row["rollback_unchanged"] = readouts(exp, base, case) == row["clean"]
        if not row["rollback_unchanged"]:
            raise AssertionError("Editing a copy modified the original cache.")

        def compare(direction):
            values = (unit(direction) * dose).astype(np.float32) if dose and norm(direction) > 1e-8 else zero
            return timed(exp, lambda: readouts(exp, selected_cache(exp, base, records, case, values), case))

        row["fixed"] = compare(first) if first is not None else compare(zero)
        row["random"] = compare(rng.normal(size=zero.shape).astype(np.float32))
        with torch.no_grad():
            start = perf_counter()
            donor = exp.prefill(case[1][1])
            difference = cache_delta(base, donor, records, case[-1]).cpu().numpy()
            row["rebuild"] = {"reads": readouts(exp, donor, case), "seconds": perf_counter() - start}
        row["donor"] = compare(difference)
        row["full_donor"] = timed(exp, lambda: readouts(exp, selected_cache(exp, base, records, case, difference), case))
        temporary = args.output.with_suffix(".next.json")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        temporary.replace(args.output)
        print(subject, row["committed"], f"dose {dose:.2f}", trace["final_margins"], flush=True)

    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
