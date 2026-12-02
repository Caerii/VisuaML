"""Prospective architectural memory benchmark over synthetic event programs."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from computational_motifs import (
    BASE,
    COMPOSITIONS,
    EventBatch,
    diagnostic_order,
    identify,
    predictions,
)
from evaluate_j_search import digest, write

LIBRARY = {**BASE, **COMPOSITIONS}
SOURCE = ("first", "last", "sum", "count", "queue", "stack", "max")
STREAM = (
    ("first", "fresh"),
    ("last", "long"),
    ("sum", "skew"),
    ("conditional_sum", "fresh"),
    ("unknown", "long"),
    ("related_first", "fresh"),
    ("conditional_sum", "long"),
    ("recent_max", "fresh"),
    ("min", "skew"),
    ("recent_max", "long"),
    ("mixed", "fresh"),
    ("count", "rare"),
    ("stack", "long"),
    ("queue", "skew"),
    ("conditional_last", "fresh"),
    ("recent_last", "long"),
    ("conditional_sum", "skew"),
    ("unknown", "skew"),
    ("recent_max", "skew"),
    ("first", "long"),
)
ARMS = (
    "fixed",
    "source",
    "nearest",
    "meta",
    "empty",
    "frozen",
    "growing",
    "halving",
    "symbolic",
)
SEEDS = (126041, 126089, 126099, 126101, 126107, 126113)
CAPS = (0.065, 0.135)
MINIMUM, MARGIN = 0.85, 0.10
LABELED = 32


def generate(seed, n, width, shift):
    rng = np.random.default_rng(seed)
    if shift == "skew":
        keys = (rng.random((n, width)) ** 3 * 4).astype(int)
    else:
        keys = rng.integers(4, size=(n, width))
    query = rng.integers(4, size=n)
    if shift == "rare":
        keys = (query[:, None] + rng.integers(1, 4, size=keys.shape)) % 4
        keys[:, 0] = query
        keys[: max(1, n // 8), 2] = query[: max(1, n // 8)]
    return EventBatch(
        np.stack(
            (keys, rng.integers(8, size=keys.shape), rng.integers(2, size=keys.shape)),
            -1,
        ),
        np.column_stack((query, rng.integers(2, size=n))),
    )


def target(rule, batch):
    if rule == "unknown":
        first, last = (LIBRARY[k].apply(batch) for k in ("first", "last"))
        return (3 * first + 5 * last + 1) % 8
    if rule == "mixed":
        first, last = (LIBRARY[k].apply(batch) for k in ("first", "last"))
        return np.where(batch.query[:, 0] % 2 == 0, first, last)
    return LIBRARY[rule].apply(batch)


def input_features(batch):
    # The generalist has raw chronological slots, including predicates.
    n, length, _ = batch.events.shape
    slots = np.zeros((n, 16, 3), dtype=np.float32)
    slots[:, :length] = batch.events / np.array([3, 7, 1], dtype=np.float32)
    return torch.from_numpy(
        np.column_stack((slots.reshape(n, -1), batch.query)).astype(np.float32)
    )


def features(batch, motif):
    x = input_features(batch)
    structure = (
        torch.zeros(len(x), 8)
        if motif is None
        else F.one_hot(torch.from_numpy(LIBRARY[motif].apply(batch)), 8).float()
    )
    return torch.cat((x, structure), 1)


def fit(seed, batch, y, motif, deadline, update_limit=None):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(58, 32), nn.Tanh(), nn.Linear(32, 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    x, labels = features(batch, motif), torch.from_numpy(y)
    rng = np.random.default_rng(seed + 3419)
    steps = 0
    saved = None

    def advance(until, count=None):
        nonlocal steps, saved
        while perf_counter() < until and (count is None or steps < count):
            idx = rng.integers(len(labels), size=48)
            loss = F.cross_entropy(model(x[idx]), labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 12 == 0:
                candidate = deepcopy(model.state_dict())
                if perf_counter() <= until:
                    saved = (steps, candidate)
        return steps

    def checkpoint(limit):
        state = deepcopy(model.state_dict()) if steps else None
        if state is not None and perf_counter() <= limit:
            return model, steps
        if saved is None:
            return None, 0
        step, state = saved
        model.load_state_dict(state)
        return model, step

    advance(deadline, update_limit)
    return model, advance, checkpoint


@torch.no_grad()
def accuracy(model, batch, labels, motif):
    if model is None:
        return 0.0
    return float(np.mean(model(features(batch, motif)).argmax(1).numpy() == labels))


def schema(batch):
    keys, _, flags = batch.events.transpose(2, 0, 1)
    return [
        keys.shape[1] / 16,
        float(flags.mean()),
        float((keys == batch.query[:, :1]).mean()),
        float(batch.query[:, 1].mean()),
    ]


def build_source():
    rows = []
    start = perf_counter()
    for i, rule in enumerate(SOURCE):
        seed = 41021 + 101 * i
        train, dev = (generate(seed + off, 256, 8, "fresh") for off in (0, 1))
        yt, yd = (target(rule, batch) for batch in (train, dev))
        scores = {}
        for key in (None, *BASE):
            before = perf_counter()
            model, _, _ = fit(seed, train, yt, key, before + 1, 24)
            scores[str(key)] = {
                "accuracy": accuracy(model, dev, yd, key),
                "seconds": perf_counter() - before,
            }
        best = max(scores, key=lambda name: scores[name]["accuracy"])
        rows.append(
            {"rule": rule, "schema": schema(dev), "scores": scores, "best": best}
        )
    return {"rows": rows, "seconds": perf_counter() - start}


def search(seed, train, yt, dev, yd, candidates, started, cap):
    # Keep the trained winner and give every finalist its previous steps.
    screening_until = started + cap * 0.55
    finalists = {}
    for key in candidates:
        if perf_counter() >= screening_until:
            break
        model, advance, checkpoint = fit(seed, train, yt, key, screening_until, 3)
        if advance(0) == 3:
            finalists[key] = (model, advance, checkpoint, accuracy(model, dev, yd, key))
    if not finalists:
        model, advance, checkpoint = fit(seed, train, yt, None, started + cap - 0.002)
        model, steps = checkpoint(started + cap)
        return None, model, steps, True
    ranked = sorted(finalists, key=lambda k: finalists[k][3], reverse=True)
    for rung in (6, 12):
        survivors = ranked[: max(1, len(ranked) // 2)]
        results = {}
        for key in survivors:
            model, advance, checkpoint, _ = finalists[key]
            if advance(screening_until, rung) == rung:
                results[key] = (
                    model,
                    advance,
                    checkpoint,
                    accuracy(model, dev, yd, key),
                )
        if len(results) != len(survivors):
            break
        finalists.update(results)
        ranked = sorted(results, key=lambda k: results[k][3], reverse=True)
    winner = ranked[0]
    _, advance, checkpoint, _ = finalists[winner]
    advance(started + cap - 0.002)
    model, steps = checkpoint(started + cap)
    return winner, model, steps, True


def execute(arm, state, source, seed, train, yt, dev, yd, cap):
    started = perf_counter()
    chosen = None
    decision = "reuse"
    events = {"labels_used": 0, "search": False}
    if arm == "source":
        average = {
            key: np.mean([r["scores"][key]["accuracy"] for r in source["rows"]])
            for key in source["rows"][0]["scores"]
        }
        chosen = max(average, key=average.get)
        chosen = None if chosen == "None" else chosen
    elif arm in ("nearest", "meta"):
        profile = np.array([r["schema"] for r in source["rows"]])
        current = np.asarray(schema(dev))
        if arm == "nearest":
            chosen = source["rows"][
                int(np.linalg.norm(profile - current, axis=1).argmin())
            ]["best"]
        else:
            z = np.column_stack((np.ones(len(profile)), profile))
            candidates = list(source["rows"][0]["scores"])
            y = np.asarray(
                [
                    [r["scores"][k]["accuracy"] for k in candidates]
                    for r in source["rows"]
                ]
            )
            beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 0.1, z.T @ y)
            chosen = candidates[int((np.r_[1, current] @ beta).argmax())]
        chosen = None if chosen == "None" else chosen
    elif arm in ("empty", "frozen", "growing", "symbolic"):
        candidate_outputs = predictions(state, dev)
        fit_rule = identify(candidate_outputs, yd, MINIMUM, MARGIN)
        chosen, decision = fit_rule.motif, fit_rule.status
        events["labels_used"] = len(yd)
    if arm == "symbolic":
        return (
            chosen,
            None,
            {
                "decision": decision,
                "steps": 0,
                "seconds": perf_counter() - started,
                **events,
            },
        )
    if arm == "halving" or (arm in ("empty", "frozen", "growing") and chosen is None):
        # Uncertain cases start with the generalist, then use the same short race.
        chosen, model, steps, used = search(
            seed, train, yt, dev, yd, [None, *BASE], started, cap
        )
        events["search"] = used
        events["labels_used"] = len(yd)
    else:
        model, advance, checkpoint = fit(seed, train, yt, chosen, started + cap - 0.002)
        model, steps = checkpoint(started + cap)
    spent = perf_counter() - started
    return (
        chosen,
        model,
        {"decision": decision, "steps": steps, "seconds": spent, **events},
    )


def study(protocol, source):
    rows = []
    diagnostic = []
    discovery = []
    for cap in protocol["caps"]:
        for master in protocol["seeds"]:
            growing = dict(BASE)
            for task_id, (rule, shift) in enumerate(protocol["stream"]):
                seed = master + 1009 * task_id
                dev = generate(seed + 1, 128, 8, shift)
                train = generate(seed, 512, 8, shift)
                admission = generate(seed + 2, 96, 9, shift)
                train_y, dev_y = target(rule, train), target(rule, dev)
                chosen_rows = []
                for arm in np.random.default_rng(seed + 3).permutation(ARMS):
                    state = (
                        {} if arm == "empty" else growing if arm == "growing" else BASE
                    )
                    selected, model, spend = execute(
                        arm,
                        state,
                        source,
                        seed,
                        train,
                        train_y,
                        dev.take(slice(0, LABELED)),
                        dev_y[:LABELED],
                        cap,
                    )
                    chosen_rows.append((arm, selected, model, spend))
                # A task's sealed outcomes cannot drive enrollment.
                started = perf_counter()
                fit_rule = identify(
                    predictions(LIBRARY, admission),
                    target(rule, admission),
                    minimum=0.97,
                    margin=0.08,
                )
                if fit_rule.motif in COMPOSITIONS and fit_rule.motif not in growing:
                    growing[fit_rule.motif] = LIBRARY[fit_rule.motif]
                    discovery.append(
                        {
                            "seed": master,
                            "task": task_id,
                            "cap": cap,
                            "motif": fit_rule.motif,
                            "labels": len(admission.events),
                            "seconds": perf_counter() - started,
                        }
                    )
                for arm, _, _, spend in chosen_rows:
                    if arm == "growing":
                        spend["admission_seconds"] = perf_counter() - started
                        spend["admission_labels"] = len(admission.events)
                width = 14 if shift == "long" else 10 if shift == "skew" else 8
                test = generate(seed + 900000, 192, width, shift)
                test_y = target(rule, test)
                for arm, selected, model, spend in chosen_rows:
                    scored_at = perf_counter()
                    if arm == "symbolic":
                        value = (
                            float(np.mean(LIBRARY[selected].apply(test) == test_y))
                            if selected
                            else 0.0
                        )
                    else:
                        value = accuracy(model, test, test_y, selected)
                    rows.append(
                        {
                            "seed": master,
                            "task": task_id,
                            "rule": rule,
                            "shift": shift,
                            "cap": cap,
                            "policy": arm,
                            "selected": selected,
                            "accuracy": value,
                            "verification_seconds": perf_counter() - scored_at,
                            **spend,
                        }
                    )
                if cap == protocol["caps"][0]:
                    diagnostic.extend(diagnostics(master, task_id, dev, dev_y, rule))
            print(cap, master, flush=True)
    return {"rows": rows, "diagnostic": diagnostic, "discoveries": discovery}


def diagnostics(seed, task, pool, labels, rule):
    rows = []
    for noise in (0, 0.1):
        rng = np.random.default_rng(seed + task)
        damaged = labels.copy()
        changed = rng.random(len(labels)) < noise
        damaged[changed] = (damaged[changed] + 1) % 8
        t = perf_counter()
        outputs = predictions(LIBRARY, pool)
        evaluation_seconds = perf_counter() - t
        t = perf_counter()
        active = diagnostic_order(outputs, len(labels), len(labels))
        acquisition_seconds = perf_counter() - t
        for sample in (1, 2, 4, 8, 16, 32, 64, 128):
            for method, order in (
                ("random", rng.permutation(len(labels))),
                ("active", active),
            ):
                idx = order[:sample]
                t = perf_counter()
                picked = identify({k: v[idx] for k, v in outputs.items()}, damaged[idx])
                rows.append(
                    {
                        "seed": seed,
                        "task": task,
                        "rule": rule,
                        "labels": sample,
                        "noise": noise,
                        "method": method,
                        "selected": picked.motif,
                        "status": picked.status,
                        "correct": picked.motif == rule,
                        "decision_seconds": perf_counter() - t,
                        "pool_seconds": evaluation_seconds,
                        "ranking_seconds": acquisition_seconds
                        if method == "active"
                        else 0,
                    }
                )
    return rows


def main():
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
    # Trigger framework setup before timing either source discovery or online arms.
    torch.optim.AdamW(nn.Linear(1, 1).parameters())
    source = build_source()
    source_path = args.directory / "source.json"
    write(source_path, source)
    protocol = {
        "caps": CAPS[:1] if args.smoke else CAPS,
        "seeds": SEEDS[:1] if args.smoke else SEEDS,
        "stream": STREAM[:5] if args.smoke else STREAM,
        "policies": ARMS,
        "source_sha": digest(source_path),
        "torch": str(torch.__version__),
        "decision": {"minimum": MINIMUM, "margin": MARGIN, "labels": LABELED},
        "source_code": {
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(__file__).with_name("computational_motifs.py"),
            )
        },
    }
    write(frozen, protocol)
    write(
        args.directory / "results.json",
        {"manifest_sha": digest(frozen), **study(protocol, source)},
    )


if __name__ == "__main__":
    main()
