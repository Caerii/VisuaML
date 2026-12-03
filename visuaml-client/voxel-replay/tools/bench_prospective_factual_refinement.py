"""Prospectively test native-probe gates for refining donor-free factual edits."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bench_distributed_factual_attention import apply, branch, contains_answer, greedy_batch, pack
from bench_sparse_attention_seed_refinement import MULTIPLIERS, RADIUS, choose, correction, verified
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, cache_delta, context, unchanged
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_attention import readouts
from qwen_reversible_attention import CAP, selected_cache, solve_recipient
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


FIXTURES = (
    ("Austria", "amber cup", "paper kite", "silver spoon"),
    ("Greece", "stone cup", "tin drum", "copper ring"),
    ("Norway", "gray coat", "blue bucket", "woven mat"),
    ("Portugal", "iron key", "wooden shelf", "cream bowl"),
    ("Japan", "red ribbon", "brass bell", "green glove"),
)
SENTINEL = "\nAt the front desk, someone set down an envelope."
HELD = (
    "\nThe records clerk waited for the front door to close.",
    "\nThere was a brief pause. The office settled into silence.",
    "\nThe witness arrived after lunch.",
    "\nA courier crossed the yard with the morning delivery.",
)
MARGIN = .5
POLICIES = ("seed", "always_refine", "exact_gate", "margin_gate", "rebuild")


def clock(exp):
    if exp.device.type == "cuda":
        torch.cuda.synchronize(exp.device)
    return perf_counter()


def probe(exp, base, case, text=""):
    with torch.no_grad():
        suffix = exp.ids(text)
        active = exp.replay(suffix, exp.repeat_cache(base, 1)).past_key_values if suffix else base
        return {"reads": readouts(exp, active, case), "serial": True}


def refine(exp, seed, case, sites, layers, direct, sentinel):
    start = clock(exp)
    positions = tuple(case[-1][name].start for name in ("first", "second"))
    traces, labels = [], []
    for fitted in (case, with_delay(case, exp.ids(SENTINEL))):
        for i, (cue, tokens) in enumerate(zip(fitted[4], (case[2][1], case[2][0], case[3]), strict=True)):
            traces.append(branch(exp, seed, cue, tokens, layers, positions))
            labels.extend([i == 0]*len(tokens))
    data = pack(traces, labels)
    step = correction(data, (len(sites), 2, 2, data[1].shape[-1]), interaction=False)
    states = {"seed": seed}
    probes = {"seed": {"direct": direct, "fit": sentinel}}
    for scale in MULTIPLIERS:
        staged, realized = apply(exp, seed, sites, positions, scale*step)
        name = f"{scale:g}"
        states[name] = staged
        probes[name] = {"realized_increment_norm": realized, "direct": probe(exp, staged, case)}
        if verified(probes[name]["direct"]):
            probes[name]["fit"] = probe(exp, staged, case, SENTINEL)
    eligible = [name for name in states if name != "seed" and "fit" in probes[name]]
    selected = choose(probes, eligible)
    return states[selected], {"selected": selected, "trials": probes,
                              "seconds": clock(exp)-start}


def policy_states(seed, refined, corrected, sentinel):
    failed = not verified(sentinel)
    uncertain = failed or sentinel["reads"]["notebook"]["first_margin"] < MARGIN
    states = {
        "seed": seed,
        "always_refine": refined,
        "exact_gate": refined if failed else seed,
        "margin_gate": refined if uncertain else seed,
        "rebuild": corrected,
    }
    return states, {"always_refine": True, "exact_gate": failed, "margin_gate": uncertain, "seed": False,
                    "rebuild": False}


def evaluate(exp, case, states):
    distinct, groups = [], {}
    for name, cache in states.items():
        if id(cache) not in groups:
            groups[id(cache)] = len(distinct)
            distinct.append(cache)
    rows = []
    for text in HELD:
        suffix = exp.ids(text)
        if contains_answer(exp, suffix, case[2][1]):
            raise ValueError("Held-out continuation contains the replacement.")
        measured = greedy_batch(exp, distinct, suffix, case)
        rows.append({name: measured[groups[id(cache)]] for name, cache in states.items()})
    return rows


def aggregate(rows, only_seed=False):
    totals = {k: dict(cases=0, n=0, joint=0, target=0, guards=0, refinement_calls=0, seconds=0.)
              for k in POLICIES}
    gate = {"seed_with_any_holdout_failure": 0, "seed_failing_sentinel": 0,
            "seed_failing_both": 0}
    for row in rows:
        if "holdout" not in row or (only_seed and not row["seed_admitted"]):
            continue
        if row["seed_admitted"]:
            sentinel_failure = not verified(row["sentinel"])
            holdout_failure = not all(verified(p["seed"]) for p in row["holdout"])
            gate["seed_with_any_holdout_failure"] += holdout_failure
            gate["seed_failing_sentinel"] += sentinel_failure
            gate["seed_failing_both"] += sentinel_failure and holdout_failure
        for arm,tally in totals.items():
            tally["cases"] += 1
            tally["refinement_calls"] += row["refinement_called"][arm]
            tally["seconds"] += row["policy_seconds"][arm]
            for probe in row["holdout"]:
                reads = probe[arm]["reads"]
                tally["n"] += 1
                tally["target"] += reads["notebook"]["exact"]
                tally["guards"] += reads["archive"]["exact"] and reads["country"]["exact"]
                tally["joint"] += verified(probe[arm])
    return {"policies": totals, "gate_diagnostic": gate}


def run(args):
    torch.set_num_threads(2)
    raw = args.footprint.read_bytes()
    shape = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (shape["checkpoint"], shape["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint or tokenizer differs from the frozen write footprint.")
    selected = [Site(s["layer"], s["head"], s["region"], tuple(s["fields"]))
                for s in shape["selected_before_pruning"]]
    if any(s.region != "code" or s.fields != ("keys", "values") for s in selected):
        raise ValueError("Expected frozen pairs of code key/value records.")
    sites = [(s.layer, s.head) for s in selected]
    records = code_records(selected)
    exp = Experiment(args.checkpoint, args.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    layers = {exp.layers[layer].self_attn: (i, head) for i, (layer, head) in enumerate(sites)}
    rows = []
    report = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "footprint_sha256": sha256(raw).hexdigest(), "seed_cap": CAP,
              "refinement_radius": RADIUS, "sentinel": SENTINEL, "heldout_texts": HELD,
              "margin_gate": MARGIN, "rows": rows}
    for fixture in FIXTURES:
        row = {"fixture": fixture}
        rows.append(row)
        item = context(exp, fixture, *CONTEXTS[0][1:])
        if item is None:
            row["excluded"] = "tokenization"
            continue
        case, old = item
        if any(contains_answer(exp, tokens, case[2][1])
               for tokens in (case[1][0], exp.ids(SENTINEL))):
            raise ValueError("An input leaks the requested replacement.")
        start = clock(exp)
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        baseline = probe(exp, base, case)
        prefill = clock(exp)-start
        row["initial"] = baseline
        if not unchanged(baseline["reads"], old):
            row["excluded"] = "clean original recall"
            print(fixture[0], row["excluded"], flush=True)
            continue
        start = clock(exp)
        zero = np.zeros((len(records), exp.model.config.text_config.head_dim), dtype=np.float32)
        patch, _, trace = solve_recipient(exp, base, records, case, zero)
        staged = selected_cache(exp, base, records, case, patch)
        direct = probe(exp, staged, case)
        seed_seconds = prefill + clock(exp)-start
        admitted = verified(direct)
        row.update(seed_admitted=admitted, direct=direct, cold_trace=trace,
                   tensor_dose=float(cache_delta(base, staged, records, case[-1]).norm().item()))
        start = clock(exp)
        with torch.no_grad():
            corrected = exp.prefill(case[1][1])
        rebuild_seconds = clock(exp)-start
        if admitted:
            start = clock(exp)
            sentinel = probe(exp, staged, case, SENTINEL)
            sentinel_seconds = clock(exp)-start
            refined, refit = refine(exp, staged, case, sites, layers, direct, sentinel)
            states, called = policy_states(staged, refined, corrected, sentinel)
            row.update(sentinel=sentinel, refinement=refit)
        else:
            sentinel_seconds, refit = 0., {"seconds": 0.}
            states = {name: corrected if name == "rebuild" else base for name in POLICIES}
            called = dict.fromkeys(POLICIES, False)
        row["policy_seconds"] = {name: (rebuild_seconds if name == "rebuild" else
                                       seed_seconds + (sentinel_seconds if name != "seed" else 0) +
                                       refit["seconds"] * called[name]) for name in POLICIES}
        row["refinement_called"] = called
        row["holdout"] = evaluate(exp, case, states)
        report["all_eligible"] = aggregate(rows)
        report["admitted_seeds"] = aggregate(rows, only_seed=True)
        tmp = args.output.with_suffix(".next.json")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(args.output)
        print(fixture[0], admitted, called,
              {name: sum(verified(p[name]) for p in row["holdout"]) for name in POLICIES}, flush=True)
    report["all_eligible"] = aggregate(rows)
    report["admitted_seeds"] = aggregate(rows, only_seed=True)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"attention.native_refinement_gate.{policy}", "motif",
                              "Behavior-verified correction of a factual cache state",
                              tags=("qwen", "factual_cache", "guarded_generation", policy),
                              evidence={"scope": "fresh distinct-archive cases",
                                        "checkpoint": args.checkpoint.name, "counts": record})
        for policy, record in report["admitted_seeds"]["policies"].items()
    ])
    return {**report, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
