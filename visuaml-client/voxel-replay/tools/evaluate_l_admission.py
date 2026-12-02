"""Measure cost-aware motif admission with quality-matched continuation."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

from computational_motifs import BASE, COMPOSITIONS, identify, predictions
from evaluate_j_search import digest, write
from evaluate_k_memory import LIBRARY, accuracy, fit, generate, target

ARMS = ("frozen", "halving", "always", "growing")
CAP = 0.100
LABEL_PRICE = 0.001
ADMISSION = 24
QUALITY = 0.95
QUALITY_MARGIN = 0.01
SEEDS = tuple(221011 + 211 * i for i in range(10))
PHASES = {
    "recurring": (
        "first",
        "conditional_sum",
        "unknown",
        "last",
        "recent_max",
        "conditional_sum",
        "count",
        "recent_max",
        "mixed",
        "conditional_sum",
        "sum",
        "recent_max",
        "stack",
        "conditional_count",
        "conditional_sum",
        "recent_max",
        "last",
        "conditional_count",
        "unknown",
        "conditional_sum",
        "recent_max",
        "count",
        "conditional_count",
        "first",
    ),
    "sparse": (
        "first",
        "conditional_sum",
        "unknown",
        "last",
        "recent_max",
        "related_first",
        "sum",
        "min",
        "mixed",
        "conditional_last",
        "conditional_count",
        "stack",
        "unknown",
        "queue",
        "recent_sum",
        "max",
        "count",
        "unknown",
        "last",
        "first",
        "recent_count",
        "mixed",
        "sum",
        "queue",
    ),
}


def panel(rule, seed, n, length, style):
    batch = generate(seed, n, length, style)
    return batch, target(rule, batch)


def train(seed, train_data, dev_data, chosen, start):
    """Stop every policy at the same development quality or hard wall deadline."""
    deadline = start + CAP
    train_x, train_y = train_data
    dev_x, dev_y = dev_data
    if chosen is None:
        screened = {}
        screen = start + CAP * 0.55
        for key in (None, *BASE):
            if perf_counter() >= screen:
                break
            model, advance, checkpoint = fit(seed, train_x, train_y, key, screen, 3)
            if advance(0) == 3 and perf_counter() < screen:
                screened[key] = (
                    model,
                    advance,
                    checkpoint,
                    accuracy(model, dev_x, dev_y, key),
                )
        if screened:
            ranked = sorted(screened, key=lambda k: screened[k][3], reverse=True)
            for rung in (6, 12):
                survivors = ranked[: max(1, len(ranked) // 2)]
                values = {}
                for key in survivors:
                    model, advance, checkpoint, _ = screened[key]
                    if advance(screen, rung) == rung:
                        values[key] = accuracy(model, dev_x, dev_y, key)
                if len(values) != len(survivors):
                    break
                ranked = sorted(values, key=values.get, reverse=True)
            chosen = ranked[0]
            model, advance, checkpoint, _ = screened[chosen]
        else:
            model, advance, checkpoint = fit(seed, train_x, train_y, None, deadline, 0)
    else:
        model, advance, checkpoint = fit(seed, train_x, train_y, chosen, deadline, 0)
    metric = 0.0
    while perf_counter() < deadline - 0.002:
        steps = advance(deadline - 0.002, advance(0) + 8)
        metric = accuracy(model, dev_x, dev_y, chosen)
        if metric >= QUALITY or steps == 0:
            break
    model, steps = checkpoint(deadline)
    return chosen, model, steps, metric


def calibrate():
    """Measure time potentially saved on later tasks without using stream outcomes."""
    started = perf_counter()
    pairs = []
    for i, rule in enumerate(("sum", "first", "max", "stack") * 2):
        seed = 190771 + i * 199
        data = panel(rule, seed, 512, 8, "fresh")
        dev = panel(rule, seed + 1, 64, 8, "fresh")
        times = {}
        for method in np.random.default_rng(seed).permutation(("reuse", "search")):
            begin = perf_counter()
            _, _, steps, metric = train(
                seed, data, dev, rule if method == "reuse" else None, begin
            )
            times[method] = perf_counter() - begin
            times[f"{method}_quality"] = metric
            times[f"{method}_steps"] = steps
        pairs.append(times)
    return {
        "pairs": pairs,
        "seconds": perf_counter() - started,
        "saving": max(0.0, median(p["search"] - p["reuse"] for p in pairs)),
    }


def admission_candidate(catalogue, dev):
    x, y = dev
    # Already labeled examples nominate an absent rule. They cannot confirm it.
    nominated = identify(predictions(LIBRARY, x), y, minimum=0.97, margin=0.09)
    if nominated.motif in COMPOSITIONS and nominated.motif not in catalogue:
        return nominated.motif
    return None


def purchase(saving, remaining, label_price, n=ADMISSION):
    """A declared recurrence prior discounts benefit near the end of a stream."""
    expected_reuses = min(2.0, remaining * 0.15)
    return saving * expected_reuses > label_price * n + 0.003


def admit(policy, catalogue, decision, dev, get_panel, remaining, saving, price):
    start = perf_counter()
    chosen, labels, reason = None, 0, "known"
    if policy == "always":
        candidates = LIBRARY
        n = 96
    elif decision == "matched":
        candidates = {}
        n = 0
    else:
        proposal = admission_candidate(catalogue, dev)
        if proposal is None:
            candidates, n, reason = {}, 0, "no_supported_alternative"
        elif not purchase(saving, remaining, price):
            candidates, n, reason = {}, 0, "cost_exceeds_estimated_savings"
        else:
            candidates, n = {**catalogue, proposal: LIBRARY[proposal]}, ADMISSION
    if n and remaining:
        batch, y = get_panel(n)
        labels = n
        scored = identify(predictions(candidates, batch), y, minimum=1.0, margin=0.12)
        if scored.motif in COMPOSITIONS and scored.motif not in catalogue:
            chosen = scored.motif
            catalogue[chosen] = LIBRARY[chosen]
        reason = "admitted" if chosen else "independent_confirmation_failed"
    elif n:
        reason = "no_remaining_tasks"
    return {
        "admitted": chosen,
        "labels": labels,
        "reason": reason,
        "seconds": perf_counter() - start,
    }


def study(protocol, calibration):
    outcomes = []
    for stream, sequence in protocol["streams"].items():
        for master in protocol["seeds"]:
            libraries = {name: dict(BASE) for name in ARMS}
            for i, rule in enumerate(sequence):
                seed = master + 1009 * i
                # Style and length change independently of the required operation.
                style = ("fresh", "skew", "fresh")[i % 3]
                start = perf_counter()
                training = panel(rule, seed, 512, 8, style)
                development = panel(rule, seed + 1, 64, 8, style)
                common = perf_counter() - start
                candidates = []
                for name in np.random.default_rng(seed + 11).permutation(ARMS):
                    start = perf_counter()
                    cat = libraries[name]
                    voted = (
                        None
                        if name == "halving"
                        else identify(predictions(cat, development[0]), development[1])
                    )
                    selected = voted.motif if voted else None
                    chosen, model, steps, metric = train(
                        seed, training, development, selected, start
                    )
                    online = perf_counter() - start
                    intake = {
                        "admitted": None,
                        "seconds": 0.0,
                        "labels": 0,
                        "reason": "disabled",
                    }
                    if name in ("always", "growing"):
                        intake = admit(
                            name,
                            cat,
                            voted.status,
                            development,
                            lambda n: panel(rule, seed + 2, n, 9, style),
                            len(sequence) - i - 1,
                            calibration["saving"],
                            protocol["nominal_label_seconds"],
                        )
                    candidates.append(
                        (
                            name,
                            chosen,
                            model,
                            {
                                "online_seconds": online,
                                "common_seconds": common,
                                "admission": intake,
                                "search": selected is None,
                                "updates": steps,
                                "development_accuracy": metric,
                            },
                        )
                    )
                # Open held-out labels only after each policy has finished training and admission.
                holdout = panel(
                    rule, seed + 900000, 256, 14 if i % 3 == 1 else 8, style
                )
                for name, chosen, model, spend in candidates:
                    start = perf_counter()
                    exact = accuracy(model, *holdout, chosen)
                    outcomes.append(
                        {
                            "stream": stream,
                            "seed": master,
                            "task": i + 1,
                            "rule": rule,
                            "policy": name,
                            "chosen": chosen,
                            "accuracy": exact,
                            "verification_seconds": perf_counter() - start,
                            **spend,
                        }
                    )
            print(stream, master, flush=True)
    return outcomes


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = args.directory / "frozen.json"
    if plan.exists():
        raise FileExistsError(plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    calibration = calibrate()
    calibration_path = args.directory / "calibration.json"
    write(calibration_path, calibration)
    protocol = {
        "seeds": (195023,) if args.smoke else SEEDS,
        "streams": {k: v[:6] if args.smoke else v for k, v in PHASES.items()},
        "cap": CAP,
        "policies": ARMS,
        "nominal_label_seconds": LABEL_PRICE,
        "quality_margin": QUALITY_MARGIN,
        "quality_target": QUALITY,
        "calibration_sha": digest(calibration_path),
        "torch": str(torch.__version__),
        "source": {
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(__file__).with_name("evaluate_k_memory.py"),
                Path(__file__).with_name("computational_motifs.py"),
            )
        },
    }
    write(plan, protocol)
    outcomes = study(protocol, calibration)
    write(args.directory / "results.json", {"plan_sha": digest(plan), "rows": outcomes})


if __name__ == "__main__":
    main()
