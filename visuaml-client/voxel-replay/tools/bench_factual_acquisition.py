"""Benchmark a single-Jacobian initializer for guarded factual cache edits."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bench_distributed_factual_attention import contains_answer
from bench_prospective_factual_refinement import FIXTURES, clock
from bench_qwen_answer_free_edits import probe_batch
from bench_qwen_matched_cache_placement import greedy_batch, stacked_caches
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, cache_delta, context, unchanged
from qwen_donor_free_attention import readouts
from qwen_reversible_attention import CAP, FRACTIONS, RADIUS, cap_point, objective, selected_cache, solve_recipient
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


FRESH = (
    ("Canada", "gold coin", "paper cup", "violet lamp"),
    ("Sweden", "linen scarf", "bronze key", "maple board"),
    ("Germany", "green flag", "black kettle", "silver box"),
    ("Italy", "woven tray", "copper pin", "yellow fan"),
)
HELD = ("\nThe notice was stamped before the office closed.",
        "\nNo one spoke while the elevator doors were closing.",
        "\nThe afternoon visitor left an envelope beside the clock.")
H = .8
ROUNDS = 4
POLICIES = ("serial", "one_jacobian", "screen_then_serial", "rebuild")
FIELDS = ("conv_states", "recurrent_states", "keys", "values")


@torch.no_grad()
def batch_margins(exp, base, records, case, proposals):
    """Replay one-token native kernels with one cache per proposal and read."""
    caches = [selected_cache(exp, base, records, case, values) for values in proposals]
    cache = stacked_caches(exp, caches)
    for layer in cache.layers:
        for field in FIELDS:
            v = getattr(layer, field, None)
            if v is not None:
                setattr(layer, field, v.repeat_interleave(3, dim=0))
    targets = (case[2][1], case[2][0], case[3])
    suffixes = [q + label[:-1] for q,label in zip(case[4], targets, strict=True)]
    horizon = max(map(len,suffixes))
    sequence = torch.zeros((len(proposals), 3, horizon), dtype=torch.long, device=exp.device)
    by_query = [[] for _ in range(3)]
    for i, seq in enumerate(suffixes):
        sequence[:, i, :len(seq)] = torch.as_tensor(seq, device=exp.device)
    for t in range(horizon):
        out = exp.step(sequence[:, :, t].reshape(-1, 1), cache)
        cache = out.past_key_values
        for query, (cue, labels) in enumerate(zip(case[4], targets, strict=True)):
            j = t-len(cue)+1
            if not 0 <= j < len(labels):
                continue
            logits = out.logits[:, -1].reshape(len(proposals), 3, -1)[:, query].float()
            label = labels[j]
            ranks, tokens = logits.topk(2)
            rival = torch.where(tokens[:, 0] == label, ranks[:, 1], ranks[:, 0])
            by_query[query].append(logits[:, label]-rival)
    return torch.stack([x for q in by_query for x in q], dim=-1).cpu().numpy()


def basis_of(jacobian):
    """Keep the full target/guard row space from the first native derivative."""
    _, singular, vh = np.linalg.svd(jacobian.astype(np.float64), full_matrices=False)
    keep = singular > max(singular[0], 1e-30)*1e-6
    return vh[keep].astype(np.float32), singular.tolist()


def one_jacobian(exp, base, records, case, zero):
    start = clock(exp)
    target = len(case[2][1])
    _, jac = probe_batch(exp, base, records, [case], zero, True)
    basis, singular = basis_of(jac)
    shape = zero.shape
    if not len(basis):
        return zero, {"rank": 0, "seconds": clock(exp)-start, "trace": []}
    vectors = basis.reshape(-1, *shape)
    initial = np.zeros(len(basis), dtype=np.float32)
    point = zero.copy()
    trace = []
    trials = 0
    for iteration in range(ROUNDS):
        if iteration == 0:
            local = jac @ basis.T
            score = batch_margins(exp, base, records, case, [point])[0]
            trials += 1
        else:
            directions = [point, *(point+H*v for v in vectors), *(point-H*v for v in vectors)]
            seen = batch_margins(exp, base, records, case, directions)
            trials += len(directions)
            score = seen[0]
            local = (seen[1:1+len(basis)]-seen[1+len(basis):]).T / (2*H)
        if np.all(score[:target] > 0):
            greedy = readouts(exp, selected_cache(exp, base, records, case, point), case)
            if all(v["exact"] for v in greedy.values()):
                break
        # Differential steps may repair a guard already close to its boundary.
        step, residual = bounded_step(local[:target], score[:target], local[target:],
                                      np.minimum(score[target:]-.125, 0.), .5, RADIUS)
        if not np.any(step):
            break
        options = [cap_point(((initial + f*step) @ basis).reshape(shape), CAP) for f in FRACTIONS]
        measured = batch_margins(exp, base, records, case, options)
        trials += len(options)
        acceptable = []
        history = []
        for i, row in enumerate(measured):
            safe = bool(np.all(row[target:] > 0))
            if not safe and np.all(row[target:] >= -.125):
                replay = readouts(exp, selected_cache(exp, base, records, case, options[i]), case)
                safe = all(replay[name]["exact"] for name in ("archive","country"))
            change = objective(row, target)
            history.append({"fraction": FRACTIONS[i], "margins": row.tolist(), "safe": safe})
            if safe and change < objective(score, target):
                acceptable.append((change,i))
        outcome = {"iteration": iteration, "score": score.tolist(), "linear_residual": residual,
                   "trials": history, "selected": None}
        trace.append(outcome)
        if not acceptable:
            break
        _, winner = min(acceptable)
        outcome["selected"] = winner
        point = options[winner]
        initial = point.ravel() @ basis.T
    return point, {"rank": len(basis), "singular_values": singular, "batched_candidates": trials,
                   "trace": trace, "seconds": clock(exp)-start, "native_backward_pass": 1}


def joint(read):
    return all(v["exact"] for v in read["reads"].values())


def fit_one(exp, base, records, case, method):
    zero = np.zeros((len(records), exp.model.config.text_config.head_dim), dtype=np.float32)
    tick = clock(exp)
    if method == "serial":
        result, _, trace = solve_recipient(exp, base, records, case, zero)
        evidence = {"trace": trace}
    else:
        result, evidence = one_jacobian(exp, base, records, case, zero)
    staged = selected_cache(exp, base, records, case, result)
    measurement = {"reads": readouts(exp, staged, case), "serial": True}
    evidence.update(seconds=clock(exp)-tick, direct=measurement,
                    realized_norm=float(cache_delta(base, staged, records, case[-1]).norm().item()))
    return (staged if joint(measurement) else base), evidence


def totals(rows):
    out = {name: dict(cases=0, verified_seeds=0, probes=0, joint=0, guards=0, construction_seconds=0.)
           for name in POLICIES}
    for row in rows:
        if "methods" not in row:
            continue
        for policy, method in row["methods"].items():
            el = out[policy]
            el["cases"] += 1
            el["verified_seeds"] += joint(method["direct"])
            el["construction_seconds"] += method["seconds"]
            for check in row["holdout"][policy]:
                el["probes"] += 1
                el["joint"] += joint(check)
                el["guards"] += all(check["reads"][k]["exact"] for k in ("archive","country"))
    return out


def run(args):
    torch.set_num_threads(2)
    footprint = args.footprint.read_bytes()
    layout = json.loads(footprint)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (layout["checkpoint"], layout["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Footprint belongs to a different native checkpoint.")
    sites = tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                  for r in layout["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    rows = []
    report = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "footprint_sha256": sha256(footprint).hexdigest(), "holdout": HELD,
              "finite_difference_radius": H, "fast_rounds": ROUNDS, "rows": rows}
    candidates = [("bridge", FIXTURES[i]) for i in (2,3)] + [("fresh", f) for f in FRESH]
    for i, (cohort, fixture) in enumerate(candidates):
        row = {"cohort": cohort, "fixture": fixture}
        rows.append(row)
        item = context(exp, fixture, *CONTEXTS[0][1:])
        if item is None:
            row["excluded"] = "tokenization"
            continue
        case, old = item
        if contains_answer(exp, case[1][0], case[2][1]):
            raise ValueError("Original prefix contains the replacement answer.")
        start = clock(exp)
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        clean = readouts(exp, base, case)
        row["clean"] = clean
        prefill = clock(exp)-start
        if not unchanged(clean, old):
            row["excluded"] = "clean original recall"
            print(fixture[0], row["excluded"], flush=True)
            continue
        paths, measures = {}, {}
        order = ("serial","one_jacobian") if i % 2 == 0 else ("one_jacobian","serial")
        for method in order:
            paths[method], measures[method] = fit_one(exp, base, records, case, method)
        fallback = not joint(measures["one_jacobian"]["direct"])
        action = "serial" if fallback else "one_jacobian"
        paths["screen_then_serial"] = paths[action]
        measures["screen_then_serial"] = {
            "direct": measures[action]["direct"], "realized_norm": measures[action]["realized_norm"],
            "seconds": measures["one_jacobian"]["seconds"] + fallback*measures["serial"]["seconds"],
            "fallback": fallback,
        }
        start = clock(exp)
        with torch.no_grad():
            paths["rebuild"] = exp.prefill(case[1][1])
        measurement = {"reads": readouts(exp, paths["rebuild"], case), "serial": True}
        measures["rebuild"] = {"direct": measurement, "seconds": clock(exp)-start}
        for name in POLICIES[:-1]:
            measures[name]["seconds"] += prefill
        row["methods"], row["holdout"] = measures, {name: [] for name in POLICIES}
        # Avoid remeasuring the same active cache under multiple policy names.
        caches = list({id(cache): cache for cache in paths.values()}.values())
        mapping = {id(cache): i for i,cache in enumerate(caches)}
        for text in HELD:
            suffix = exp.ids(text)
            if contains_answer(exp, suffix, case[2][1]):
                raise ValueError("Held-out query history contains the replacement.")
            checks = greedy_batch(exp, caches, suffix, case)
            for name in POLICIES:
                row["holdout"][name].append(checks[mapping[id(paths[name])]])
        report["totals"] = totals(rows)
        tmp = args.output.with_suffix(".next.json")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(args.output)
        print(fixture[0], {x: (joint(y["direct"]), round(y["seconds"],2)) for x,y in measures.items()},
              {x:sum(joint(q) for q in probes) for x,probes in row["holdout"].items()}, flush=True)
    report["totals"] = totals(rows)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"attention.acquisition.{method}", "motif",
                              "Native-verified acquisition of a bounded factual cache edit",
                              tags=("qwen","factual_cache","one_jacobian",method),
                              evidence={"checkpoint": args.checkpoint.name, "counts": counts,
                                        "scope": "held-out answer-free recall after native seed verification"})
        for method, counts in report["totals"].items()
    ])
    return {**report, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint","footprint","output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
