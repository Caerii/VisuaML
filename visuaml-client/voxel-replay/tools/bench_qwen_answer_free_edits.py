"""Compare stable-write placement on held-out answer-free Qwen continuations."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bench_qwen_generated_edit_guards import greedy_bridge
from qwen_attention_code_edit import Site, code_records, prepare
from qwen_cache_address_followup import load_version
from visuaml.fast_weights import bounded_step
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_attention import readouts, synthesis_cache
from qwen_donor_free_memory import clone_graph
from qwen_reversible_attention import CAP, DISTRACTOR, FRACTIONS, RADIUS, cap_point, norm, selected_cache
from qwen_attention_write_transfer import CONTEXTS, FIXTURES, context, unchanged
from trace_qwen_memory_edit import Experiment


REUSED = (("Switzerland", "copper bell", "satin glove"), ("Serbia", "amber vase", "wooden wheel"))
FIT = "\nThe clerk put down the pen."
HELD = (
    "\nA bus came to a stop outside.",
    "\nThe rain had stopped. Someone went out to check the gate.",
    "\nAfter the letter arrived, the clerk looked up at the clock and waited.",
    "\nThe audit began.",
)
FREE_CUE = "\nAfter filing the letter, the clerk"
ROUNDS = 5
GROUPS = ("immediate_notebook", "robust_notebook", "robust_recent")


def probe_batch(exp, base, records, cases, point, gradients):
    """Teacher-force aligned branches through the native one-token kernel."""
    case = cases[0]
    labels = (case[2][1], case[2][0], case[3])
    branches = [(q, y) for condition in cases for q, y in zip(condition[4], labels, strict=True)]
    width = max(len(q) + len(y) - 1 for q, y in branches)
    branches_at = [[] for _ in range(width)]
    inputs = torch.zeros((len(branches), width), device=exp.device, dtype=torch.long)
    for i, (query, ys) in enumerate(branches):
        seq = query + ys[:-1]
        inputs[i, :len(seq)] = torch.as_tensor(seq, device=exp.device)
        for j, y in enumerate(ys):
            branches_at[len(query) - 1 + j].append((i, y))
    with torch.set_grad_enabled(gradients):
        delta = torch.tensor(point, device=exp.device, requires_grad=gradients)
        cache = synthesis_cache(base, records, case[-1], delta)
        for layer in cache.layers:
            for name in ("conv_states", "recurrent_states", "keys", "values"):
                v = getattr(layer, name, None)
                if v is not None:
                    repeat = (len(branches),) + (1,) * (v.ndim - 1)
                    setattr(layer, name, v.repeat(*repeat))
        per_branch = [[] for _ in branches]
        for t, scheduled in enumerate(branches_at):
            out = exp.step(inputs[:, t:t+1], cache)
            cache = clone_graph(out.past_key_values) if gradients else out.past_key_values
            for i, expected in scheduled:
                logits = out.logits[i, -1].float()
                top, ids = logits.topk(2)
                best_other = torch.where(ids[0] == expected, top[1], top[0])
                per_branch[i].append(logits[expected] - best_other)
        scores = torch.stack([x for row in per_branch for x in row]).reshape(len(cases), -1)
        active = scores.min(dim=0).values
        jacobian = None
        if gradients:
            jacobian = torch.stack([
                torch.autograd.grad(margin, delta, retain_graph=i+1 < active.numel())[0].flatten()
                for i, margin in enumerate(active)
            ]).cpu().numpy()
    return scores.detach().cpu().numpy(), jacobian


def fit(exp, base, records, cases):
    """Linearize the worst margin per output token, with a native line search."""
    point = np.zeros((len(records), exp.model.config.text_config.head_dim), dtype=np.float32)
    targets = len(cases[0][2][1])
    trials, jacobians = 1, 0
    start = perf_counter()
    scores, _ = probe_batch(exp, base, records, cases, point, False)
    guards = scores[:, targets:] >= .125
    constrained = guards.all(axis=0)

    def merit(out):
        weakest = out.min(axis=0)
        return float(np.maximum(.5 - weakest[:targets], 0).sum() +
                     3 * np.maximum(.125 - weakest[targets:], 0).sum())

    loss = merit(scores)
    history = [{"loss": loss, "scores": scores.tolist(), "dose": 0.}]
    for _ in range(ROUNDS):
        if loss == 0:
            break
        _, jac = probe_batch(exp, base, records, cases, point, True)
        jacobians += 1
        weakest = scores.min(axis=0)
        step, _ = bounded_step(jac[:targets], weakest[:targets], jac[targets:][constrained],
                               np.zeros(int(constrained.sum())), .5, RADIUS)
        accepted = False
        proposals = []
        for scale in FRACTIONS:
            proposed = cap_point(point + scale * step.reshape(point.shape), CAP)
            v, _ = probe_batch(exp, base, records, cases, proposed, False)
            trials += 1
            objective = merit(v)
            admissible = bool(np.all(v[:, targets:][guards] > 0))
            proposals.append({"scale": scale, "loss": objective, "admissible": admissible})
            if admissible and objective < loss:
                accepted = True
                point, scores, loss = proposed, v, objective
                break
        history.append({"loss": loss, "scores": scores.tolist(), "dose": norm(point), "trials": proposals})
        if not accepted:
            break
    return point, {"seconds": perf_counter() - start, "trials": trials, "gradient_evals": jacobians,
                   "history": history, "dose": norm(point)}


def placement(case, recent):
    if not recent:
        return case
    end = len(case[1][0])
    return (*case[:-1], {**case[-1], "first": slice(end-2, end-1), "second": slice(end-1, end)})


def contains_answer(exp, suffix, expected):
    n = len(expected)
    if any(suffix[i:i+n] == expected for i in range(len(suffix)-n+1)):
        return True
    text = " ".join(exp.tokenizer.decode(suffix).casefold().split())
    answer = " ".join(exp.tokenizer.decode(expected).casefold().split())
    return answer in text


@torch.no_grad()
def evaluate(exp, base, case):
    def probes(suffix):
        advanced = exp.replay(suffix, exp.repeat_cache(base, 1)).past_key_values if suffix else base
        return {"answer_seen": contains_answer(exp, suffix, case[2][1]),
                "tokens": suffix, "text": exp.tokenizer.decode(suffix),
                "reads": readouts(exp, advanced, case)}

    cue = exp.ids(FREE_CUE)
    tokens = greedy_bridge(exp, base, cue)
    return {"direct": probes([]), "fit": probes(exp.ids(FIT)),
            "held_out": [probes(exp.ids(text)) for text in HELD],
            "free": probes(cue + tokens)}


def summary(rows):
    def count(entries):
        return {"n": len(entries),
                "joint": sum(not p["answer_seen"] and all(r["exact"] for r in p["reads"].values()) for p in entries),
                "target": sum(not p["answer_seen"] and p["reads"]["notebook"]["exact"] for p in entries),
                "guards": sum(p["reads"]["archive"]["exact"] and p["reads"]["country"]["exact"] for p in entries),
                "answer_seen": sum(p["answer_seen"] for p in entries)}
    return {arm: {name: count([p for row in rows if "arms" in row
                               if arm in row["arms"]
                               for p in (row["arms"][arm]["held_out"] if name == "held_out"
                                         else [row["arms"][arm][name]])])
                  for name in ("direct", "fit", "held_out", "free")}
            for arm in (*GROUPS, "clean", "rebuilt", "saved")}


def run(args):
    torch.set_num_threads(1)
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (source["checkpoint"], source["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint or tokenizer changed.")
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                                 for r in source["selected_before_pruning"]))
    if {s.region for s in records} != {"first", "second"} or len(set(records)) != len(records):
        raise ValueError("The fixed footprint must contain distinct first/second token records.")
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    reference_raw = args.receipt.read_bytes()
    reference = json.loads(reference_raw)
    if (reference["checkpoint"], reference["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Saved comparison patch has a different model or tokenizer.")
    saved = {r["subject"]: r for r in reference["rows"]}
    rows = []
    report = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
              "footprint_sha256": sha256(raw).hexdigest(),
              "reference_sha256": sha256(reference_raw).hexdigest(),
              "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "radius": RADIUS, "cap": CAP, "rounds": ROUNDS, "device": args.device, "rows": rows}

    fixtures = [(x[0], x[1], x[2], "stored_case_protocol") for x in REUSED]
    fixtures += [(x[0], x[2], x[3], "distinct_archive") for x in FIXTURES[:2]]
    distinct = {x[0]: x for x in FIXTURES[:2]}
    for subject, old, new, cohort in fixtures:
        row = {"subject": subject, "cohort": cohort, "requested": new}
        rows.append(row)
        if cohort == "distinct_archive":
            item = context(exp, distinct[subject], *CONTEXTS[0][1:])
            case, old_ids = item if item else (None, None)
        else:
            case, old_ids = prepare(exp, subject, old, new, DISTRACTOR), exp.ids(" " + old)
        if case is None:
            row["excluded"] = "token boundaries"
            continue
        if contains_answer(exp, case[1][0], case[2][1]):
            raise ValueError("The clean prefix already contains the requested answer.")
        with torch.no_grad():
            base, rebuilt = (exp.prefill(tokens) for tokens in case[1])
            direct = readouts(exp, base, case)
        row["eligibility"] = direct
        if not unchanged(direct, old_ids):
            row["excluded"] = "native clean recall"
            print(subject, row["excluded"], flush=True)
            continue
        row["arms"] = {}
        for arm in GROUPS:
            placed = placement(case, arm == "robust_recent")
            fit_cases = [placed]
            if arm != "immediate_notebook":
                fit_cases.append(with_delay(placed, exp.ids(FIT)))
            edit, receipt = fit(exp, base, records, fit_cases)
            stage = selected_cache(exp, base, records, placed, edit)
            row["arms"][arm] = {**evaluate(exp, stage, case), "optimizer": receipt}
            print(subject, arm, receipt["dose"], receipt["seconds"], flush=True)
        row["arms"].update(clean=evaluate(exp, base, case), rebuilt=evaluate(exp, rebuilt, case))
        if cohort == "stored_case_protocol":
            with torch.no_grad():
                previous = load_version(args, exp, saved[subject], tokenizer, 1)
            row["arms"]["saved"] = evaluate(exp, previous, case)
        report["totals"] = summary(rows)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    report["totals"] = summary(rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "receipt", "registry", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
