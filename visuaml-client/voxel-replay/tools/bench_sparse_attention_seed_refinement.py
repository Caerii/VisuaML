"""Refine verified factual cache edits with bounded local attention proposals."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_distributed_factual_attention import (
    FIT, HELD as NEW_HELD, apply, branch, contains_answer, greedy_batch, native, pack, predict,
)
from bench_guarded_attention_generation import NOTEBOOK_CASES
from bench_qwen_answer_free_edits import HELD
from qwen_attention_code_edit import prepare
from qwen_cache_address_followup import load_version
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_attention import readouts
from qwen_reversible_attention import DISTRACTOR
from trace_qwen_memory_edit import Experiment


RADIUS = 3.5
MULTIPLIERS = (.5, .75, 1.)
MODES = ("exact_mix", "additive")
STEPS = 48


def correction(data, shape, interaction):
    point = torch.zeros(shape, requires_grad=True)
    clean, targets = data[-2:]
    floor = torch.where(targets, torch.maximum(clean, torch.full_like(clean, .5)),
                        torch.minimum(clean, torch.full_like(clean, .25)))
    opt = torch.optim.Adam((point,), lr=.06)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        scores = predict(data, point, interaction)
        gap = (floor-scores).clamp_min(0).square()
        loss = torch.where(targets, gap, 8*gap).sum() + .012 * point.square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            point.mul_(RADIUS / point.norm().clamp_min(RADIUS))
    return point.detach()


def verified(read):
    return all(x["exact"] for x in read["reads"].values())


def choose(probes, choices):
    """Use fit-only native reads. A failed proposal leaves the seed active."""
    best, best_rank = "seed", (verified(probes["seed"]["fit"]),
                               probes["seed"]["fit"]["reads"]["notebook"]["first_margin"])
    for name in choices:
        direct, fitted = (probes[name][key] for key in ("direct", "fit"))
        if not verified(direct) or not all(fitted["reads"][x]["exact"] for x in ("archive","country")):
            continue
        rank = verified(fitted), fitted["reads"]["notebook"]["first_margin"]
        if rank > best_rank:
            best, best_rank = name, rank
    return best


def run(args):
    torch.set_num_threads(2)
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    manifest = args.receipt.read_bytes()
    saved = json.loads(manifest)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    expected = (args.checkpoint.name, tokenizer)
    if any((x["checkpoint"], x["tokenizer_sha256"]) != expected for x in (source, saved)):
        raise ValueError("Footprint and seed must refer to the running checkpoint and tokenizer.")
    if any(x["region"] != "code" or x["fields"] != ["keys", "values"]
           for x in source["selected_before_pruning"]):
        raise ValueError("Expected key/value pairs at the known code positions.")
    sites = [(x["layer"], x["head"]) for x in source["selected_before_pruning"]]
    exp = Experiment(args.checkpoint, args.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    layers = {exp.layers[layer].self_attn: (i, head) for i, (layer, head) in enumerate(sites)}
    rows = []
    manifest_by_name = {r["subject"]: r for r in saved["rows"]}
    for subject, old, new in NOTEBOOK_CASES:
        case = prepare(exp, subject, old, new, DISTRACTOR)
        if case is None:
            raise ValueError(f"Registered case lost its token alignment: {subject}")
        with torch.no_grad():
            seed = load_version(args, exp, manifest_by_name[subject], tokenizer, 1)
        positions = (case[-1]["first"].start, case[-1]["second"].start)
        traces, desired = [], []
        for fitted in (case, with_delay(case, exp.ids(FIT))):
            for i, (cue, labels) in enumerate(zip(fitted[4], (case[2][1], case[2][0], case[3]), strict=True)):
                traces.append(branch(exp, seed, cue, labels, layers, positions))
                desired.extend([i == 0]*len(labels))
        data = pack(traces, desired)
        shape = (len(sites), 2, 2, data[1].shape[-1])
        caches = {"seed": seed}
        outcomes = {"seed": {}}
        plans = {}
        for mode in MODES:
            proposal = correction(data, shape, interaction=mode == "exact_mix")
            plans[mode] = []
            for scale in MULTIPLIERS:
                staged, dose = apply(exp, seed, sites, positions, scale*proposal)
                name = f"{mode}.{scale:g}"
                caches[name], outcomes[name] = staged, {}
                plans[mode].append(name)
                outcomes[name]["increment_norm"] = dose
        for label, text in (("direct", ""), ("fit", FIT)):
            suffix = exp.ids(text)
            for name, cache in caches.items():
                with torch.no_grad():
                    active = exp.replay(suffix, exp.repeat_cache(cache, 1)).past_key_values if suffix else cache
                    outcomes[name][label] = {"reads": readouts(exp, active, case), "serial": True}
        if not verified(outcomes["seed"]["direct"]):
            rows.append({"subject": subject, "excluded": "seed failed direct checks",
                         "fit_arms": outcomes})
            print(subject, "seed failed direct checks", flush=True)
            continue
        choices = {mode: choose(outcomes, proposals) for mode, proposals in plans.items()}
        # Assess fit-selected states only. Holdout outcomes cannot change the selection.
        after = {name: [] for name in ("seed", *MODES)}
        chosen = [caches["seed"], *(caches[choices[mode]] for mode in MODES)]
        for text in (*HELD, *NEW_HELD):
            suffix = exp.ids(text)
            if contains_answer(exp, suffix, case[2][1]):
                raise ValueError("A held-out continuation contains the replacement.")
            for name, result in zip(after, greedy_batch(exp, chosen, suffix, case), strict=True):
                after[name].append(result)
        rows.append({"subject": subject, "seed_scores": data[-2].tolist(), "fit_arms": outcomes,
                     "selected": choices, "holdout": after})
        print(subject, choices, {name: sum(verified(x) for x in probes) for name,probes in after.items()}, flush=True)
    totals = {name: sum(verified(x) for row in rows if "holdout" in row for x in row["holdout"][name])
              for name in ("seed", *MODES)}
    return {"checkpoint": args.checkpoint.name, "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "footprint_sha256": sha256(raw).hexdigest(), "registry_sha256": sha256(manifest).hexdigest(),
            "fit": FIT, "holdout": (*HELD, *NEW_HELD), "radius": RADIUS, "steps": STEPS,
            "totals": totals, "rows": rows}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "receipt", "registry", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
