"""Test cold-start adaptive motif memory on changing task and label markets."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn

from adaptive_motif_memory import AdaptiveMotifMemory, pays_for_confirmation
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
from evaluate_n_cold_reuse import admission as online_admission
from motif_recurrence import MotifRecurrence
from motif_reuse_savings import ReuseSavings

SEEDS = tuple(617003 + 317 * i for i in range(8))
POLICIES = ("frozen", "halving", "online", "adaptive")
DESIGNS = ("turnover", "price_shock", "return")
LENGTH = 64
EARLY = ("conditional_sum", "recent_max")
LATE = ("conditional_count", "recent_sum")


def generate_streams(seeds):
    layouts = {}
    for seed in seeds:
        for family, design in enumerate(DESIGNS):
            rng = np.random.default_rng([seed, 607, family])
            order = list(map(str, rng.choice(KNOWN, LENGTH)))

            def block(lo, hi, count, rules):
                for j, i in enumerate(
                    sorted(rng.choice(np.arange(lo, hi), count, replace=False))
                ):
                    order[i] = rules[j % len(rules)]

            block(2, 20, 10, EARLY)
            if design == "turnover":
                block(24, 63, 20, LATE)
            elif design == "price_shock":
                block(23, 52, 18, LATE)
                block(52, 64, 8, LATE)
            else:
                block(24, 40, 7, LATE[:1])
                block(44, 64, 13, EARLY[:1])
            # These tasks exercise outright rejection and overlapping semantics.
            for index, rule in (
                (0, "unknown"),
                (20, "mixed"),
                (40, "unknown"),
                (43, "mixed"),
            ):
                order[index] = rule
            quote = [LABEL_PRICE] * LENGTH
            if design == "price_shock":
                quote[22:34] = [0.004] * 12
                quote[34:52] = [0.012] * 18
            if design == "return":
                quote[22:44] = [0.008] * 22
            layouts[f"{design}/{seed}"] = {"rules": order, "quotes": quote}
    return layouts


def adaptive_admission(
    state, costs, bank, vote, dev, buy_panel, step, remaining, quote
):
    start = perf_counter()
    proposal = (
        vote.motif if vote.status == "matched" else admission_candidate(bank, dev)
    )
    proposal = proposal if proposal in COMPOSITIONS else None
    saving = costs.estimate(proposal) if proposal else None
    forecast = state.forecast(proposal, step, remaining) if proposal else 0.0
    bought, accepted, blocked_by_price = 0, None, False
    if vote.status == "matched":
        reason = "already_known"
    elif proposal is None:
        reason = "unsupported"
    elif not pays_for_confirmation(forecast, saving, quote, ADMISSION):
        blocked_by_price = quote > LABEL_PRICE and pays_for_confirmation(
            forecast, saving, LABEL_PRICE, ADMISSION
        )
        reason = "quote_too_high" if blocked_by_price else "insufficient_value"
    else:
        x, y = buy_panel(ADMISSION)
        bought = ADMISSION
        verdict = identify(
            predictions({**bank, proposal: LIBRARY[proposal]}, x),
            y,
            minimum=1.0,
            margin=0.12,
        )
        if verdict.motif == proposal:
            state.activate(proposal)
            accepted = proposal
        reason = "admitted" if accepted else "confirmation_failed"
    return {
        "proposal": proposal,
        "saving": saving,
        "forecast": forecast,
        "labels": bought,
        "blocked_by_price": blocked_by_price,
        "admitted": accepted,
        "reason": reason,
        "seconds": perf_counter() - start,
    }


def run(plan):
    rows = []
    for key, layout in plan["streams"].items():
        family, seed = key.split("/")
        seed = int(seed)
        before = perf_counter()
        adaptive = AdaptiveMotifMemory(**plan["adaptive"])
        adaptive_cost = ReuseSavings()
        adaptive_setup = perf_counter() - before
        before = perf_counter()
        online = MotifRecurrence()
        online_cost = ReuseSavings()
        online_bank = dict(BASE)
        online_setup = perf_counter() - before
        for i, (rule, quote) in enumerate(
            zip(layout["rules"], layout["quotes"], strict=True), 1
        ):
            task_seed = seed + 1009 * i
            style = "skew" if i % 3 == 1 else "fresh"
            before = perf_counter()
            training = panel(rule, task_seed, 512, 8, style)
            dev = panel(rule, task_seed + 1, 64, 8, style)
            common = perf_counter() - before
            chosen_models = []

            def buy_panel(n):
                return panel(rule, task_seed + 2, n, 9, style)

            for policy in np.random.default_rng(task_seed).permutation(POLICIES):
                start = perf_counter()
                rested, returned = (), None
                if policy == "adaptive":
                    rested = adaptive.sleep(i)
                    bank = adaptive.catalogue()
                else:
                    bank = online_bank if policy == "online" else BASE
                vote = (
                    None
                    if policy == "halving"
                    else identify(predictions(bank, dev[0]), dev[1])
                )
                selected = vote.motif if vote else None
                if policy == "adaptive" and vote.status != "matched":
                    returned = adaptive.check_dormant(dev, vote)
                    if returned:
                        bank = adaptive.catalogue()
                        vote = identify(predictions(bank, dev[0]), dev[1])
                        if vote.motif != returned:
                            raise ValueError(
                                "reactivation disagrees with full development vote"
                            )
                        selected = returned
                chosen, trained, updates, _ = train(
                    task_seed, training, dev, selected, start
                )
                observed = perf_counter() - start
                intake = {"admitted": None, "labels": 0, "seconds": 0.0}
                extra = 0.0
                qualified = False
                remaining = len(layout["rules"]) - i
                if policy in ("online", "adaptive"):
                    if policy == "adaptive":
                        intake = adaptive_admission(
                            adaptive,
                            adaptive_cost,
                            bank,
                            vote,
                            dev,
                            buy_panel,
                            i,
                            remaining,
                            quote,
                        )
                    else:
                        intake = online_admission(
                            online,
                            online_cost,
                            online_bank,
                            vote,
                            dev,
                            buy_panel,
                            remaining,
                            quote,
                        )
                    started_update = perf_counter()
                    qualified = bool(
                        selected
                        and trained is not None
                        and accuracy(trained, *dev, chosen) >= QUALITY
                    )
                    name = intake["proposal"]
                    if policy == "adaptive":
                        adaptive_cost.observe(
                            name,
                            observed,
                            searched=selected is None,
                            qualified=qualified,
                        )
                        adaptive.observe(name, i)
                    else:
                        online_cost.observe(
                            name,
                            observed,
                            searched=selected is None,
                            qualified=qualified,
                        )
                        online.observe(name)
                    extra = perf_counter() - started_update
                setup = (
                    adaptive_setup
                    if policy == "adaptive"
                    else online_setup
                    if policy == "online"
                    else 0.0
                )
                chosen_models.append(
                    (
                        chosen,
                        trained,
                        {
                            "stream": family,
                            "seed": seed,
                            "task": i,
                            "rule": rule,
                            "policy": policy,
                            "quote": quote,
                            "fit_seconds": observed,
                            "online_seconds": observed
                            + extra
                            + (setup if i == 1 else 0.0),
                            "common_seconds": common,
                            "admission": intake,
                            "updates": updates,
                            "search": selected is None,
                            "qualified_reuse": qualified,
                            "dormancy": rested,
                            "reactivation": returned,
                        },
                    )
                )
            held = panel(rule, task_seed + 900000, 256, 14 if i % 3 == 2 else 8, style)
            for chosen, model, r in chosen_models:
                t = perf_counter()
                value = accuracy(model, *held, chosen)
                rows.append(
                    {
                        **r,
                        "chosen": chosen,
                        "accuracy": value,
                        "verification_seconds": perf_counter() - t,
                    }
                )
        print(family, seed, flush=True)
    return rows


def charge_at_quote(row):
    a = row["admission"]
    return {
        **row,
        "admission": {**a, "seconds": a["seconds"] + row["quote"] * a["labels"]},
    }


def audit(plan, rows):
    index = {(r["stream"], r["seed"], r["policy"], r["task"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(POLICIES) * sum(
        len(x["rules"]) for x in plan["streams"].values()
    ):
        raise ValueError("trial ledger is incomplete or duplicated")
    results = {}
    verified = 0
    for family in DESIGNS:
        groups = {
            p: [
                [
                    index[family, seed, p, i + 1]
                    for i in range(len(plan["streams"][f"{family}/{seed}"]["rules"]))
                ]
                for seed in plan["seeds"]
            ]
            for p in POLICIES
        }
        for seed, group in zip(plan["seeds"], groups["adaptive"], strict=True):
            state, costs = AdaptiveMotifMemory(**plan["adaptive"]), ReuseSavings()
            quotes = plan["streams"][f"{family}/{seed}"]["quotes"]
            for i, row in enumerate(group, 1):
                a = row["admission"]
                if quotes[i - 1] != row["quote"] or tuple(
                    row["dormancy"]
                ) != state.sleep(i):
                    raise ValueError("quote or dormancy differs from frozen history")
                if row["reactivation"]:
                    if row["reactivation"] not in state.dormant or row["search"]:
                        raise ValueError("unexpected reactivation")
                    state.activate(row["reactivation"])
                name = a["proposal"]
                expected = state.forecast(name, i, len(group) - i) if name else 0.0
                saving = costs.estimate(name) if name else None
                if a["forecast"] != expected or a["saving"] != saving:
                    raise ValueError("forecast differs from prefix reconstruction")
                if a["labels"] and (
                    a["labels"] != ADMISSION
                    or not pays_for_confirmation(
                        expected, saving, quotes[i - 1], ADMISSION
                    )
                ):
                    raise ValueError("purchase exceeded current quote gate")
                if a["admitted"]:
                    if a["admitted"] != name or not a["labels"]:
                        raise ValueError("admission lacks matching invoice")
                    state.activate(name)
                costs.observe(
                    name,
                    row["fit_seconds"],
                    searched=row["search"],
                    qualified=row["qualified_reuse"],
                )
                state.observe(name, i)
                verified += 1
        summary = {}
        for p, group in groups.items():
            flat = [r for stream in group for r in stream]
            summary[p] = {
                "accuracy": mean(r["accuracy"] for r in flat),
                "labels": sum(r["admission"]["labels"] for r in flat),
                "expensive_labels": sum(
                    r["admission"]["labels"] for r in flat if r["quote"] > LABEL_PRICE
                ),
                "label_seconds": sum(
                    r["admission"]["labels"] * r["quote"] for r in flat
                ),
                "price_blocks": sum(
                    r["admission"].get("blocked_by_price", False) for r in flat
                ),
                "searches": sum(r["search"] for r in flat),
                "dormancy_events": sum(len(r["dormancy"]) for r in flat),
                "reactivations": sum(bool(r["reactivation"]) for r in flat),
                "wrong_reactivations": sum(
                    r["reactivation"] is not None and r["reactivation"] != r["rule"]
                    for r in flat
                ),
                "seconds": mean(
                    sum(bill(r, r["quote"]) for r in stream) for stream in group
                ),
                "purchase_quotes": dict(
                    Counter(str(r["quote"]) for r in flat if r["admission"]["labels"])
                ),
            }
        charged = {
            p: [[charge_at_quote(r) for r in stream] for stream in group]
            for p, group in groups.items()
        }
        results[family] = {
            "summary": summary,
            "comparisons": {
                p: compare(
                    list(zip(charged["adaptive"], charged[p], strict=True)),
                    0.0,
                    0.0,
                    plan["quality_margin"],
                )
                for p in ("frozen", "halving", "online")
            },
        }
    return {"audited_adaptive_decisions": verified, "streams": results}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.directory.mkdir(parents=True, exist_ok=True)
    manifest = a.directory / "frozen.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    seeds = SEEDS[:1] if a.smoke else SEEDS
    layouts = generate_streams(seeds)
    if a.smoke:
        layouts = {
            k: {name: values[:8] for name, values in row.items()}
            for k, row in layouts.items()
        }
    root = Path(__file__).resolve().parent
    names = (
        Path(__file__).name,
        "adaptive_motif_memory.py",
        "evaluate_n_cold_reuse.py",
        "evaluate_l_admission.py",
        "evaluate_k_memory.py",
        "motif_recurrence.py",
        "motif_reuse_savings.py",
        "computational_motifs.py",
        "audit_l_admission.py",
    )
    plan = {
        "streams": layouts,
        "seeds": seeds,
        "policies": POLICIES,
        "cap": CAP,
        "quality_margin": QUALITY_MARGIN,
        "quality_target": QUALITY,
        "torch": str(torch.__version__),
        "adaptive": {"window": 20, "prior_exposure": 8, "forecast_horizon": 24},
        "files": {f: digest(root / f) for f in names},
    }
    write(manifest, plan)
    rows = run(plan)
    write(
        a.directory / "results.json",
        {"frozen_sha": digest(manifest), "audit": audit(plan, rows), "rows": rows},
    )


if __name__ == "__main__":
    main()
