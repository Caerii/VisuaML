"""Optimize fixed attention cache records from output targets and recipient state."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import (DISTRACTORS, HOLDOUT, Site, code_records, evaluate, generate_batch, prepare)
from qwen_donor_free_memory import clone_graph, margin
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


GOAL = 0.5
GUARD_DROP = 0.25


def synthesis_cache(base, records, spans, update):
    result = clone_graph(base)
    for site, delta in zip(records, update, strict=True):
        cache = getattr(result.layers[site.layer], site.fields[0])
        position = spans[site.region].start
        cache[0, site.head, position] = (cache[0, site.head, position].float() + delta).to(cache.dtype)
    return result


def margins(exp, cache, query, expected, smooth):
    for token in query[:-1]:
        cache = clone_graph(exp.step([[token]], cache).past_key_values)
    token = query[-1]
    scores = []
    for label in expected:
        result = exp.step([[token]], cache)
        scores.append(margin(result.logits, label, soft=smooth)[0])
        cache = clone_graph(result.past_key_values)
        token = label
    return torch.stack(scores)


def measure(exp, base, records, case, values, gradient):
    _, _, (old, target), country, questions, spans = case
    update = torch.tensor(values, dtype=torch.float32, device=exp.device, requires_grad=gradient)
    scores, gradients = [], []
    with torch.set_grad_enabled(gradient):
        for i, (query, expected) in enumerate(zip(questions, (target, old, country), strict=True)):
            res = margins(exp, synthesis_cache(base, records, spans, update), query, expected, gradient and i == 0)
            group = tuple(res.unbind()) if i == 0 else (res.min(),)
            for j, signal in enumerate(group):
                scores.append(float(signal.detach()))
                if gradient:
                    jac = torch.autograd.grad(signal, update, retain_graph=j + 1 < len(group))[0]
                    gradients.append(jac.detach().cpu().numpy().reshape(-1))
            del res, group
    return np.asarray(scores), np.asarray(gradients)


@torch.no_grad()
def readouts(exp, cache, case):
    _, _, (old, target), country, questions, _ = case
    return {label: generate_batch(exp, query, clone_graph(cache), expected, 1)[0]
            for label, query, expected in zip(("notebook", "archive", "country"), questions,
                                              (target, old, country), strict=True)}


def solve(exp, base, records, case, iterations, radius, budget, width):
    values = np.zeros((len(records), width), dtype=np.float32)
    scores, jac = measure(exp, base, records, case, values, True)
    guard_floor = np.maximum(scores[2:] - GUARD_DROP, 0)

    def merit(out):
        return float(np.maximum(GOAL - out[:2], 0).sum() + 2 * np.maximum(guard_floor - out[2:], 0).sum())

    history = [{"margins": scores.tolist(), "norm": 0., "merit": merit(scores)}]
    for i in range(iterations):
        if merit(scores) == 0:
            break
        drift = np.minimum(scores[2:] - guard_floor, 0)
        step, residual = bounded_step(jac[:2], scores[:2], jac[2:], drift, GOAL, radius)
        best = None
        for fraction in (1., .5, .25):
            proposed = (values + fraction * step.reshape(values.shape)).astype(np.float32)
            norm = np.linalg.norm(proposed)
            if norm > budget:
                proposed *= budget / norm
            measured, _ = measure(exp, base, records, case, proposed, False)
            if best is None or merit(measured) < merit(best[1]):
                best = proposed, measured, fraction
        proposed, measured, fraction = best
        accepted = merit(measured) < merit(scores)
        history.append({"iteration": i + 1, "accepted": accepted, "fraction": fraction,
                        "margins": measured.tolist(), "norm": float(np.linalg.norm(proposed)),
                        "merit": merit(measured), "linear_residual": residual})
        if not accepted:
            break
        values, scores = proposed, measured
        if i + 1 < iterations and merit(scores) > 0:
            scores, jac = measure(exp, base, records, case, values, True)
    return values, history


def run(args):
    raw = args.footprint.read_bytes()
    receipt = json.loads(raw)
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if receipt["checkpoint"] != args.checkpoint.name or receipt["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("The attention footprint belongs to a different checkpoint or tokenizer.")
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                                 for r in receipt["selected_before_pruning"]))
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    width = exp.model.config.text_config.head_dim
    if width != receipt["head_width"]:
        raise ValueError("Frozen footprint head width mismatch.")
    rng = np.random.default_rng(46103)
    output = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer_hash, "torch": str(torch.__version__),
              "device": args.device, "footprint_sha256": sha256(raw).hexdigest(), "records": [vars(r) for r in records],
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "goal": GOAL, "guard_drop": GUARD_DROP, "iterations": args.iterations,
              "radius": args.radius, "budget": args.budget, "rows": []}
    for subject, old, target in HOLDOUT[:args.cases]:
        case = prepare(exp, subject, old, target, DISTRACTORS[1])
        row = {"subject": subject, "old": old, "target": target}
        if case is None:
            row["excluded"] = "tokenization"
        else:
            texts, (prefix, updated), (old_ids, _), _, _, _ = case
            with torch.no_grad():
                base = exp.prefill(prefix)
            clean = readouts(exp, base, case)
            row.update(prefix=texts[0], clean=clean)
            if clean["notebook"]["tokens"] != old_ids or not all(clean[p]["exact"] for p in ("archive", "country")):
                row["excluded"] = "recipient_behavior"
            else:
                start = perf_counter()
                delta, row["history"] = solve(exp, base, records, case, args.iterations, args.radius, args.budget, width)
                row["optimization_seconds"] = perf_counter() - start
                row["edit_norm"] = float(np.linalg.norm(delta))
                random = rng.normal(size=delta.shape).astype(np.float32)
                random *= np.linalg.norm(delta) / np.linalg.norm(random)
                with torch.no_grad():
                    row["edit"] = readouts(exp, synthesis_cache(base, records, case[-1], torch.tensor(delta, device=exp.device)), case)
                    row["matched_random"] = readouts(exp, synthesis_cache(base, records, case[-1], torch.tensor(random, device=exp.device)), case)
                    row["correction_prompt"] = readouts(exp, exp.prefill(exp.ids(texts[0] + f"\nThe new notebook code is {target}.")), case)
                    donor = exp.prefill(updated)
                    row["donor_copy"] = evaluate(exp, base, donor, [records], case, 1, (0, 1, 2))[0]
        output["rows"].append(row)
        temporary = args.output.with_suffix(".next.json")
        temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
        temporary.replace(args.output)
        print(subject, row.get("excluded", row.get("edit")), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", type=int, choices=range(1, len(HOLDOUT) + 1), default=len(HOLDOUT))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--radius", type=float, default=1.5)
    parser.add_argument("--budget", type=float, default=5.)
    args = parser.parse_args()
    if args.iterations < 1 or any(not np.isfinite(x) or x <= 0 for x in (args.radius, args.budget)):
        parser.error("Iteration count and edit budgets must be positive and finite.")
    run(args)
