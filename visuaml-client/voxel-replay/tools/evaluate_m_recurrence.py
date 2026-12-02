"""Freeze mixed streams and test learned recurrence under equal online caps."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn

from audit_l_admission import bill, compare
from computational_motifs import BASE, COMPOSITIONS, identify, predictions
from evaluate_j_search import digest, write
from evaluate_k_memory import LIBRARY, accuracy
from evaluate_l_admission import (
    ADMISSION,
    CAP,
    LABEL_PRICE,
    QUALITY,
    QUALITY_MARGIN,
    admission_candidate,
    admit,
    panel,
    train,
)
from motif_recurrence import MotifRecurrence

POLICIES = ("frozen", "halving", "prior", "learned")
SEEDS = tuple(417011 + 263 * i for i in range(8))
KNOWN = (
    "first",
    "last",
    "count",
    "sum",
    "max",
    "stack",
    "queue",
    "min",
    "related_first",
)
TEMPLATES = {
    "mixed": (
        (2, "conditional_max"),
        (4, "conditional_sum"),
        (8, "recent_max"),
        (11, "conditional_sum"),
        (13, "recent_count"),
        (15, "recent_max"),
        (19, "conditional_sum"),
        (22, "recent_sum"),
        (24, "recent_max"),
        (28, "conditional_sum"),
        (31, "recent_max"),
        (34, "conditional_sum"),
        (36, "conditional_count"),
        (39, "recent_max"),
        (42, "conditional_sum"),
        (46, "recent_max"),
        (49, "conditional_sum"),
        (53, "recent_max"),
        (56, "conditional_sum"),
        (60, "recent_max"),
    ),
    "late_recurrence": (
        (2, "conditional_max"),
        (6, "recent_sum"),
        (10, "conditional_count"),
        (15, "recent_count"),
        (22, "conditional_sum"),
        (24, "recent_max"),
        (28, "conditional_sum"),
        (32, "recent_max"),
        (35, "conditional_sum"),
        (37, "recent_max"),
        (41, "conditional_sum"),
        (43, "recent_max"),
        (46, "conditional_sum"),
        (49, "recent_max"),
        (53, "conditional_sum"),
        (55, "recent_max"),
        (59, "conditional_sum"),
        (61, "recent_max"),
    ),
    "sparse": (
        (2, "conditional_max"),
        (7, "conditional_sum"),
        (13, "recent_max"),
        (20, "recent_count"),
        (27, "recent_sum"),
        (34, "conditional_count"),
        (49, "recent_sum"),
    ),
}
LENGTH = 64


def streams(seeds):
    result = {}
    for name, events in TEMPLATES.items():
        for seed in seeds:
            rng = np.random.default_rng([seed, 689])
            sequence = list(map(str, rng.choice(KNOWN, LENGTH)))
            for position, op in events:
                index = position + int(rng.integers(-1, 2))
                while sequence[index] in COMPOSITIONS:
                    index += 1
                sequence[index] = op
            for position, op in (
                (5, "unknown"),
                (17, "mixed"),
                (38, "unknown"),
                (58, "mixed"),
            ):
                # Keep the intended number of compositions intact.
                if sequence[position] in COMPOSITIONS:
                    position += 2
                    while sequence[position] in COMPOSITIONS:
                        position += 1
                sequence[position] = op
            result[f"{name}/{seed}"] = sequence
    return result


def learn_admission(
    model, catalogue, vote, development, get_panel, remaining, saving, price
):
    started = perf_counter()
    proposal = (
        vote.motif
        if vote.status == "matched"
        else admission_candidate(catalogue, development)
    )
    candidate = proposal if proposal in COMPOSITIONS else None
    reuses = model.expected_reuses(candidate, remaining) if candidate else 0.0
    predicted_value = saving * reuses
    labels, enrolled = 0, None
    if vote.status == "matched":
        reason = "known"
    elif candidate is None:
        reason = "no_supported_alternative"
    elif predicted_value <= price * ADMISSION + 0.003:
        reason = "insufficient_recurrence"
    else:
        panel_x, panel_y = get_panel(ADMISSION)
        labels = ADMISSION
        candidates = {**catalogue, candidate: LIBRARY[candidate]}
        verdict = identify(
            predictions(candidates, panel_x), panel_y, minimum=1.0, margin=0.12
        )
        if verdict.motif == candidate:
            catalogue[candidate] = LIBRARY[candidate]
            enrolled = candidate
        reason = "admitted" if enrolled else "independent_confirmation_failed"
    model.observe(candidate)
    return {
        "admitted": enrolled,
        "proposal": candidate,
        "labels": labels,
        "reason": reason,
        "expected_reuses": reuses,
        "predicted_saving": predicted_value,
        "seconds": perf_counter() - started,
    }


def run(plan, calibration):
    rows = []
    for key, sequence in plan["streams"].items():
        name, seed = key.split("/")
        master = int(seed)
        catalogues = {policy: dict(BASE) for policy in POLICIES}
        recurrence = MotifRecurrence(**plan["recurrence"])
        for i, rule in enumerate(sequence):
            seed = master + 1009 * i
            style = "skew" if i % 3 == 1 else "fresh"
            before = perf_counter()
            training = panel(rule, seed, 512, 8, style)
            development = panel(rule, seed + 1, 64, 8, style)
            common = perf_counter() - before

            def admission_panel(count):
                return panel(rule, seed + 2, count, 9, style)

            choices = []
            for policy in np.random.default_rng(seed + 11).permutation(POLICIES):
                started = perf_counter()
                catalogue = catalogues[policy]
                vote = (
                    None
                    if policy == "halving"
                    else identify(
                        predictions(catalogue, development[0]), development[1]
                    )
                )
                selected = vote.motif if vote else None
                chosen, model, steps, _ = train(
                    seed, training, development, selected, started
                )
                online = perf_counter() - started
                remaining = len(sequence) - i - 1
                if policy == "learned":
                    bought = learn_admission(
                        recurrence,
                        catalogue,
                        vote,
                        development,
                        admission_panel,
                        remaining,
                        calibration["saving"],
                        plan["label_price"],
                    )
                elif policy == "prior":
                    bought = admit(
                        "growing",
                        catalogue,
                        vote.status,
                        development,
                        admission_panel,
                        remaining,
                        calibration["saving"],
                        plan["label_price"],
                    )
                else:
                    bought = {
                        "labels": 0,
                        "seconds": 0.0,
                        "admitted": None,
                        "reason": "disabled",
                    }
                choices.append(
                    (
                        policy,
                        chosen,
                        model,
                        {
                            "online_seconds": online,
                            "common_seconds": common,
                            "admission": bought,
                            "updates": steps,
                            "search": selected is None,
                        },
                    )
                )
            # Current outcomes are unavailable to all admissions and recurrence updates.
            heldout = panel(rule, seed + 900000, 256, 14 if i % 3 == 1 else 8, style)
            for policy, chosen, model, receipt in choices:
                started = perf_counter()
                score = accuracy(model, *heldout, chosen)
                rows.append(
                    {
                        "stream": name,
                        "seed": master,
                        "task": i + 1,
                        "rule": rule,
                        "policy": policy,
                        "accuracy": score,
                        "chosen": chosen,
                        "verification_seconds": perf_counter() - started,
                        **receipt,
                    }
                )
        print(name, master, flush=True)
    return rows


def summarize(plan, calibration, rows):
    index = {(r["stream"], r["seed"], r["policy"], r["task"]): r for r in rows}
    if len(rows) != len(index) or len(index) != sum(
        map(len, plan["streams"].values())
    ) * len(POLICIES):
        raise ValueError("incomplete or duplicated trial records")
    result = {}
    for name in TEMPLATES:
        group = {
            policy: [
                [
                    index[name, seed, policy, i + 1]
                    for i in range(len(plan["streams"][f"{name}/{seed}"]))
                ]
                for seed in plan["seeds"]
            ]
            for policy in POLICIES
        }
        summary = {}
        for policy, streams_ in group.items():
            batch = [r for stream in streams_ for r in stream]
            # "Singleton" uses the benchmark truth for analysis only.
            singletons = [
                {
                    rule
                    for rule, count in Counter(
                        plan["streams"][f"{name}/{seed}"]
                    ).items()
                    if count == 1 and rule in COMPOSITIONS
                }
                for seed in plan["seeds"]
            ]
            summary[policy] = {
                "accuracy": mean(r["accuracy"] for r in batch),
                "labels": sum(r["admission"]["labels"] for r in batch),
                "one_off_labels": sum(
                    r["admission"]["labels"]
                    for stream, rules in zip(streams_, singletons, strict=True)
                    for r in stream
                    if r["rule"] in rules
                ),
                "searches": sum(r["search"] for r in batch),
                "admissions": sum(
                    r["admission"]["admitted"] is not None for r in batch
                ),
                "seconds_per_stream": mean(
                    sum(bill(r, plan["label_price"]) for r in s) for s in streams_
                ),
            }
        comparisons = {}
        for baseline in ("prior", "frozen", "halving"):
            pairs = list(zip(group["learned"], group[baseline], strict=True))
            work = calibration["seconds"] if baseline != "prior" else 0.0
            comparisons[baseline] = {
                "prepaid": compare(
                    pairs, plan["label_price"], 0.0, plan["quality_margin"]
                ),
                "cold": compare(
                    pairs, plan["label_price"], work, plan["quality_margin"]
                ),
            }
        result[name] = {"summary": summary, "comparisons": comparisons}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    frozen = args.directory / "frozen.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    calibration = json.loads(args.calibration.read_text(encoding="utf8"))
    if not calibration["saving"] > 0 or not calibration["seconds"] >= 0:
        raise ValueError(
            "calibration requires nonnegative measured work and positive reuse saving"
        )
    (args.directory / "calibration.json").write_bytes(args.calibration.read_bytes())
    seeds = SEEDS[:1] if args.smoke else SEEDS
    orders = streams(seeds)
    if args.smoke:
        orders = {key: value[:12] for key, value in orders.items()}
    recurrence = asdict(MotifRecurrence())
    values = {k: recurrence[k] for k in ("decay", "prior_exposure", "max_reuses")}
    code = Path(__file__).resolve().parent
    names = (
        Path(__file__).name,
        "motif_recurrence.py",
        "evaluate_l_admission.py",
        "audit_l_admission.py",
        "evaluate_k_memory.py",
        "computational_motifs.py",
    )
    plan = {
        "seeds": seeds,
        "streams": orders,
        "policies": POLICIES,
        "recurrence": values,
        "label_price": LABEL_PRICE,
        "quality_margin": QUALITY_MARGIN,
        "quality_target": QUALITY,
        "cap": CAP,
        "calibration": digest(args.calibration),
        "code": {name: digest(code / name) for name in names},
        "torch": str(torch.__version__),
    }
    write(frozen, plan)
    rows = run(plan, calibration)
    write(
        args.directory / "results.json",
        {
            "frozen_sha": digest(frozen),
            "results": summarize(plan, calibration, rows),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
