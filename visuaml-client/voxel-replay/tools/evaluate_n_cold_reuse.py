"""Cold-start recurrence and timing learning, with no calibration run."""

from argparse import ArgumentParser
from collections import Counter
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
    panel,
    train,
)
from evaluate_m_recurrence import KNOWN
from motif_recurrence import MotifRecurrence
from motif_reuse_savings import ReuseSavings

POLICIES = ("frozen", "halving", "online")
SEEDS = tuple(517087 + 269 * i for i in range(8))
SHARED = ("conditional_sum", "recent_max", "conditional_count")
INFREQUENT = ("conditional_max", "recent_count", "recent_sum")
LENGTH = 64


def build_streams(seeds):
    schedules = {}
    for seed in seeds:
        rng = np.random.default_rng([seed, 870])
        for kind in ("interleaved", "late_burst", "sparse"):
            order = list(map(str, rng.choice(KNOWN, LENGTH)))
            available = set(range(1, LENGTH))
            if kind == "interleaved":
                positions = rng.choice(np.arange(3, LENGTH - 1), size=24, replace=False)
                for offset, i in enumerate(sorted(map(int, positions))):
                    order[i] = SHARED[offset % len(SHARED)]
                    available.remove(i)
                rare = rng.choice(sorted(available), size=3, replace=False)
                for i, rule in zip(rare, INFREQUENT, strict=True):
                    order[i] = rule
                    available.remove(i)
            elif kind == "late_burst":
                for i, rule in zip((4, 10, 15), INFREQUENT, strict=True):
                    order[i] = rule
                    available.remove(i)
                for offset, i in enumerate(
                    sorted(rng.choice(np.arange(20, LENGTH), size=24, replace=False))
                ):
                    order[i] = SHARED[offset % len(SHARED)]
                    available.remove(i)
            else:
                # An isolated return is separated by at least 28 other tasks.
                intro = rng.choice(np.arange(2, 32), size=6, replace=False)
                for i, rule in zip(intro, (*SHARED, *INFREQUENT), strict=True):
                    order[i] = rule
                    available.remove(i)
                reappearance = int(rng.integers(60, 63))
                order[reappearance] = SHARED[0]
                available.remove(reappearance)
            for i, rule in zip(
                rng.choice(sorted(available), size=4, replace=False),
                ("unknown", "mixed", "unknown", "mixed"),
                strict=True,
            ):
                order[i] = rule
            schedules[f"{kind}/{seed}"] = order
    return schedules


def admission(recurrence, costs, catalogue, vote, dev, confirmation, remaining, price):
    start = perf_counter()
    rule = (
        vote.motif if vote.status == "matched" else admission_candidate(catalogue, dev)
    )
    candidate = rule if rule in COMPOSITIONS else None
    saving = costs.estimate(candidate) if candidate else None
    forecast = recurrence.expected_reuses(candidate, remaining) if candidate else 0.0
    label_count, accepted = 0, None
    if vote.status == "matched":
        reason = "already_known"
    elif candidate is None:
        reason = "unsupported"
    elif forecast == 0:
        reason = "no_recurrence"
    elif saving is None:
        reason = "timings_unavailable"
    elif forecast * saving <= ADMISSION * price + 0.003:
        reason = "not_worth_buying"
    else:
        x, y = confirmation(ADMISSION)
        label_count = ADMISSION
        verdict = identify(
            predictions({**catalogue, candidate: LIBRARY[candidate]}, x),
            y,
            minimum=1.0,
            margin=0.12,
        )
        if verdict.motif == candidate:
            catalogue[candidate] = LIBRARY[candidate]
            accepted = candidate
        reason = "admitted" if accepted else "confirmation_failed"
    return {
        "proposal": candidate,
        "saving": saving,
        "expected_reuses": forecast,
        "labels": label_count,
        "admitted": accepted,
        "reason": reason,
        "seconds": perf_counter() - start,
    }


def run(plan):
    rows = []
    for key, sequence in plan["streams"].items():
        name, master = key.split("/")
        master = int(master)
        setup_started = perf_counter()
        catalogue = dict(BASE)
        costs = ReuseSavings(**plan["timing"])
        recurrence = MotifRecurrence(**plan["recurrence"])
        setup = perf_counter() - setup_started
        for i, rule in enumerate(sequence):
            seed = master + 1009 * i
            style = "skew" if i % 3 == 2 else "fresh"
            started = perf_counter()
            training = panel(rule, seed, 512, 8, style)
            dev = panel(rule, seed + 1, 64, 8, style)
            common = perf_counter() - started
            candidates = []
            for policy in np.random.default_rng(seed + 17).permutation(POLICIES):
                started = perf_counter()
                bank = catalogue if policy == "online" else BASE
                vote = (
                    None
                    if policy == "halving"
                    else identify(predictions(bank, dev[0]), dev[1])
                )
                selected = vote.motif if vote else None
                chosen, model, steps, _ = train(seed, training, dev, selected, started)
                fit_seconds = perf_counter() - started
                # Inspect the actual saved checkpoint, with the already available panel.
                qualified = False
                receipt = {"seconds": 0.0, "labels": 0, "admitted": None}
                overhead = 0.0
                if policy == "online":
                    receipt = admission(
                        recurrence,
                        costs,
                        catalogue,
                        vote,
                        dev,
                        lambda n: panel(rule, seed + 2, n, 9, style),
                        len(sequence) - i - 1,
                        plan["label_price"],
                    )
                    t = perf_counter()
                    qualified = bool(
                        selected
                        and model is not None
                        and accuracy(model, *dev, chosen) >= QUALITY
                    )
                    # This task's timing and nomination become available only after its own decision.
                    costs.observe(
                        receipt["proposal"],
                        fit_seconds,
                        searched=selected is None,
                        qualified=qualified,
                    )
                    recurrence.observe(receipt["proposal"])
                    overhead = perf_counter() - t
                candidates.append(
                    (
                        policy,
                        chosen,
                        model,
                        {
                            "common_seconds": common,
                            "online_seconds": fit_seconds + overhead,
                            "fit_seconds": fit_seconds,
                            "verification_seconds": 0.0,
                            "admission": receipt,
                            "search": selected is None,
                            "qualified_reuse": qualified,
                            "updates": steps,
                            "setup_seconds": setup
                            if policy == "online" and i == 0
                            else 0.0,
                        },
                    )
                )
            # Open held-out outcomes after every training, acquisition and state update.
            test = panel(rule, seed + 900000, 256, 14 if i % 3 == 1 else 8, style)
            for policy, chosen, model, record in candidates:
                started = perf_counter()
                result = accuracy(model, *test, chosen)
                record["verification_seconds"] = perf_counter() - started
                record["online_seconds"] += record["setup_seconds"]
                rows.append(
                    {
                        "stream": name,
                        "seed": master,
                        "task": i + 1,
                        "rule": rule,
                        "accuracy": result,
                        "chosen": chosen,
                        "policy": policy,
                        **record,
                    }
                )
        print(name, master, flush=True)
    return rows


def audit(plan, rows):
    index = {(r["stream"], r["seed"], r["policy"], r["task"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(POLICIES) * sum(
        map(len, plan["streams"].values())
    ):
        raise ValueError("missing or duplicate observations")
    estimates = 0
    results = {}
    for name in ("interleaved", "late_burst", "sparse"):
        grouped = {
            policy: [
                [
                    index[name, seed, policy, i + 1]
                    for i in range(len(plan["streams"][f"{name}/{seed}"]))
                ]
                for seed in plan["seeds"]
            ]
            for policy in POLICIES
        }
        for group in grouped["online"]:
            timing = ReuseSavings(**plan["timing"])
            recurrence = MotifRecurrence(**plan["recurrence"])
            for i, r in enumerate(group):
                a = r["admission"]
                proposed = a["proposal"]
                saving = timing.estimate(proposed) if proposed else None
                reuse = (
                    recurrence.expected_reuses(proposed, len(group) - i - 1)
                    if proposed
                    else 0.0
                )
                if saving != a["saving"] or reuse != a["expected_reuses"]:
                    raise ValueError("purchase forecast differs from prefix replay")
                if a["labels"] and (
                    saving is None
                    or saving * reuse <= ADMISSION * plan["label_price"] + 0.003
                ):
                    raise ValueError("purchase outside frozen gate")
                timing.observe(
                    proposed,
                    r["fit_seconds"],
                    searched=r["search"],
                    qualified=r["qualified_reuse"],
                )
                recurrence.observe(proposed)
                estimates += 1
        summary = {}
        for policy, groups in grouped.items():
            flat = [r for group in groups for r in group]
            singleton = 0
            for group in groups:
                counts = Counter(r["rule"] for r in group)
                singleton += sum(
                    r["admission"]["labels"] for r in group if counts[r["rule"]] == 1
                )
            summary[policy] = {
                "accuracy": mean(r["accuracy"] for r in flat),
                "labels": sum(r["admission"]["labels"] for r in flat),
                "singleton_labels": singleton,
                "searches": sum(r["search"] for r in flat),
                "seconds": mean(
                    sum(bill(r, plan["label_price"]) for r in group) for group in groups
                ),
            }
        results[name] = {
            "summary": summary,
            "comparisons": {
                p: compare(
                    list(zip(grouped["online"], grouped[p], strict=True)),
                    plan["label_price"],
                    0.0,
                    plan["quality_margin"],
                )
                for p in ("frozen", "halving")
            },
        }
    return {"prefix_estimates_verified": estimates, "streams": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    frozen = args.directory / "frozen.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Common library initialization for all policies, with no data or task execution.
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    seeds = SEEDS[:1] if args.smoke else SEEDS
    orders = build_streams(seeds)
    if args.smoke:
        orders = {key: seq[:8] for key, seq in orders.items()}
    root = Path(__file__).resolve().parent
    names = (
        Path(__file__).name,
        "evaluate_l_admission.py",
        "motif_reuse_savings.py",
        "motif_recurrence.py",
        "evaluate_k_memory.py",
        "computational_motifs.py",
    )
    plan = {
        "streams": orders,
        "seeds": seeds,
        "policies": POLICIES,
        "cap": CAP,
        "recurrence": {"decay": 0.92, "prior_exposure": 12.0, "max_reuses": 2.0},
        "timing": {"window": 16, "min_reuses": 3},
        "label_price": LABEL_PRICE,
        "quality_margin": QUALITY_MARGIN,
        "quality_target": QUALITY,
        "source_hashes": {f: digest(root / f) for f in names},
        "torch": str(torch.__version__),
    }
    write(frozen, plan)
    rows = run(plan)
    write(
        args.directory / "results.json",
        {"frozen_sha": digest(frozen), "audit": audit(plan, rows), "rows": rows},
    )
