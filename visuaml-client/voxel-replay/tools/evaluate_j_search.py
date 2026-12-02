"""Calibrate, freeze, search, then score architecture policies on sealed splits."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from j_search_tasks import (
    SCOPE_CONFIGS, SEQUENCE_CONFIGS, ZOOLOGY_REVISION, Task, held_out,
    load_zoology, score,
)

POLICIES = (
    "static", "single_random", "random_search", "validation", "early_stopping",
    "halving", "curve", "conventional", "spectral", "geometry", "motif",
    "prior", "prior_validation", "shuffled",
)


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fitted(rows, level):
    x = np.asarray([r["features"][level] for r in rows])
    y = np.asarray([r["target"] for r in rows])
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    z = (x - center) / scale
    beta = np.linalg.solve(z.T @ z + 5 * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return [center.tolist(), scale.tolist(), beta.tolist(), float(y.mean())]


def train_step(task, state, ix):
    model, opt, steps = state[ix]
    # Same stream for every candidate and policy within a search block.
    rng = np.random.default_rng([task.seed, steps, 102])
    task.batch(model, opt, rng.integers(len(task.train[0]), size=32))
    state[ix][2] += 1


def reference(name, generator):
    rows, timings = [], []
    for seed in (170009, 170021, 170027, 170033):
        task = Task(name, seed, generator)
        target = held_out(name, seed, generator)
        for ix in task.configs:
            state = {ix: [*task.build(ix), 0]}
            start = perf_counter()
            model = state[ix][0]
            loss_trace = []
            for step in range(100):
                train_step(task, state, ix)
                if step in (3, 7, 11):
                    loss_trace.append(task.features(model, ix, "validation"))
            timings.append([ix, perf_counter() - start])
            initial = {ix: [*task.build(ix), 0]}
            for _ in range(12):
                train_step(task, initial, ix)
            features = task.features(initial[ix][0], ix, "geometry")
            rows.append({
                "candidate": ix, "seed": seed,
                "features": [loss_trace] + features,
                "target": score(name, model, target)["primary"],
            })
    return rows, timings


def search(directory, task, policy, config, cap, started):
    state = {}
    record = {"policy": policy, "seed": task.seed, "cap": cap, "events": []}
    rng = np.random.default_rng([task.seed, 201])
    default = config["static"]
    active = task.configs.copy()
    if policy in ("motif", "prior", "prior_validation", "shuffled"):
        active = [i for i in active if i in config["prior"]]
    if policy == "static":
        active = [default]
    if policy in ("single_random", "prior"):
        active = [int(rng.choice(active))]
    if policy == "random_search":
        active = list(map(int, rng.choice(active, size=len(active) // 2, replace=False)))
    incumbent = active[0] if len(active) == 1 else default
    last = None

    def elapsed():
        return perf_counter() - started

    def save(ix):
        nonlocal last
        path = directory / f"incumbent-{0 if last and last['slot'] == 1 else 1}.pt"
        torch.save(state[ix][0].state_dict(), path)
        checksum = digest(path)
        spent = elapsed()
        if spent <= cap:
            last = {"candidate": ix, "steps": state[ix][2], "seconds": spent,
                    "path": path.name, "sha256": checksum,
                    "slot": int(path.stem[-1])}

    def advance(ix, count, limit):
        if ix not in state:
            state[ix] = [*task.build(ix), 0]
        while state[ix][2] < count and elapsed() < limit:
            train_step(task, state, ix)
        return state[ix][2] == count

    def event(**values):
        record["events"].append({"seconds": elapsed(), **values})

    # A valid early incumbent remains available if screening hits the deadline.
    reserve = max(0.035, 0.05 * cap)
    screening_limit = 0.70 * cap
    advance(incumbent, 1, cap - reserve)
    if state[incumbent][2]:
        save(incumbent)
    selected = incumbent
    completed = 0
    if len(active) > 1:
        stages = (4, 8, 12, 24) if policy == "halving" else (4, 8, 12)
        history = {ix: [] for ix in active}
        for step in stages:
            rankings = {}
            for ix in active:
                if elapsed() >= screening_limit or not advance(ix, step, screening_limit):
                    break
                val = task.features(state[ix][0], ix, "validation")
                history[ix].append(val)
                if policy == "early_stopping" and len(history[ix]) > 1:
                    val = min(history[ix])
                value = -val
                levels = {"conventional": 1, "spectral": 2, "geometry": 3,
                          "motif": 3, "shuffled": 3, "curve": 0}
                if step == 12 and policy in levels:
                    level = levels[policy]
                    features = history[ix] if not level else task.features(
                        state[ix][0], ix, ("", "conventional", "spectral", "geometry")[level]
                    )[level - 1]
                    center, scale, beta, offset = config["fits"][level]
                    value = float((np.asarray(features) - center) / scale @ beta + offset)
                rankings[ix] = value
            # Compare only fully completed, equally trained rungs.
            if len(rankings) != len(active) or elapsed() >= screening_limit:
                event(stage=step, partial_scores=rankings)
                break
            if step == 12 and policy == "shuffled":
                shuffled = rng.permutation(list(rankings.values()))
                rankings = dict(zip(active, map(float, shuffled)))
            selected = max(active, key=rankings.get)
            event(stage=step, scores=rankings, selected=selected)
            completed = step
            if policy == "halving" and len(active) > 1 and step in (4, 8):
                active = sorted(active, key=rankings.get, reverse=True)[:max(1, len(active) // 2)]
            if policy == "early_stopping" and step == 8:
                active = [ix for ix in active if history[ix][-1] < history[ix][0]] or [selected]
    event(decision=selected, completed_rung=completed)
    if state.get(selected) and state[selected][2]:
        save(selected)
        while elapsed() < cap - reserve:
            first = state[selected][2]
            advance(selected, first + 12, cap - reserve)
            if state[selected][2] != first:
                save(selected)
    record.update({
        "wall_seconds": elapsed(), "checkpoint": last,
        "candidate_steps": {ix: s[2] for ix, s in state.items()},
    })
    return record


def evaluate(directory, row, task, target):
    checkpoint = row["checkpoint"]
    if checkpoint is None:
        return {"primary": 0.0}
    path = directory / checkpoint["path"]
    if digest(path) != checkpoint["sha256"] or checkpoint["seconds"] > row["cap"]:
        raise ValueError(f"invalid incumbent: {path}")
    model, _ = task.build(checkpoint["candidate"])
    model.load_state_dict(torch.load(path, weights_only=True))
    start = perf_counter()
    result = score(task.name, model, target)
    return {**result, "evaluation_seconds": perf_counter() - start}


def summarize(rows, policies):
    seeds = sorted({r["seed"] for r in rows})
    by_pair = {(r["seed"], r["policy"]): r["score"]["primary"] for r in rows}
    summary = {}
    comparators = [policy for policy in policies if policy != "motif"]
    paired = np.array([[by_pair[s, "motif"] - by_pair[s, p]
                        for p in comparators] for s in seeds])
    rng = np.random.default_rng(32101)
    resample = paired[rng.integers(len(seeds), size=(12000, len(seeds)))].mean(1)
    # Familywise interval with common paired resamples and max absolute deviation.
    width = float(np.quantile(np.abs(resample - paired.mean(0)).max(1), 0.95))
    for p in policies:
        group = [r for r in rows if r["policy"] == p]
        entry = {
            "mean": float(np.mean([r["score"]["primary"] for r in group])),
            "median_seconds": float(np.median([r["wall_seconds"] for r in group])),
            "median_steps": float(np.median([
                (r["checkpoint"] or {}).get("steps", 0) for r in group
            ])),
            "missed_checkpoints": sum(r["checkpoint"] is None for r in group),
            "deadline_overruns": sum(r["wall_seconds"] > r["cap"] for r in group),
        }
        if p != "motif":
            diffs = paired[:, comparators.index(p)]
            mean = float(diffs.mean())
            entry.update(motif_minus=mean, simultaneous_95=[mean - width, mean + width],
                         motif_wins=int((diffs > 0).sum()))
        summary[p] = entry
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "search", "evaluate", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    path = args.directory
    path.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = path / "frozen.json"
    source = Path(__file__).resolve()
    code = {file.name: digest(file) for file in (source, source.with_name("j_search_tasks.py"),
            source.with_name("evaluate_developmental_architecture.py"),
            source.with_name("evaluate_scope_development.py"))}
    upstream_head = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    generator, upstream_sha = load_zoology(args.upstream)
    if upstream_head != ZOOLOGY_REVISION:
        raise ValueError("Zoology revision differs from protocol")
    if args.action == "freeze":
        if manifest.exists():
            raise FileExistsError(manifest)
        start = perf_counter()
        if args.calibration:
            archived = json.loads(args.calibration.read_text(encoding="utf8"))
            scope, portable = archived["scope"], archived["portable"]
            times, portable_times = archived["timings"]
            archive_seconds = archived.get("archive_seconds")
        else:
            scope, times = reference("scope", None)
            portable, portable_times = reference("source", None)
            archive_seconds = perf_counter() - start
        scope_default = SCOPE_CONFIGS.index(("modular", True, False))
        configs = {}
        for key, records, timings, prior, static in (
            ("scope", scope, times, [6, 7], scope_default),
            ("mqar", portable, portable_times,
             [i for i, c in enumerate(SEQUENCE_CONFIGS) if c[2]], None),
        ):
            available = sorted({r["candidate"] for r in records})
            if static is None:
                static = max(available, key=lambda i: np.mean([
                    r["target"] for r in records if r["candidate"] == i
                ]))
            reference_seconds = np.median([t for i, t in timings if i == static])
            configs[key] = {
                "static": static, "prior": prior,
                "fits": [fitted(records, level) for level in range(4)],
                "reference_seconds": float(reference_seconds),
                "cap": max(0.70, float(1.5 * reference_seconds)),
            }
        write(path / "source-fit.json", {"scope": scope, "portable": portable,
                                         "timings": [times, portable_times],
                                         "archive_seconds": archive_seconds})
        write(manifest, {
            "code": code, "upstream_commit": upstream_head, "upstream_sha256": upstream_sha,
            "seed_stream": [(410009 if args.smoke else 560009) + 127 * i for i in range(args.seeds)],
            "smoke": args.smoke, "configs": configs,
            "archive_seconds": archive_seconds,
            "freeze_seconds": perf_counter() - start,
            "source_sha256": digest(path / "source-fit.json"),
            "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "threads": 1, "device": "CPU", "practical_margin": 0.02,
        })
        print(digest(manifest), configs["scope"]["cap"], configs["mqar"]["cap"], flush=True)
        return
    frozen = json.loads(manifest.read_text(encoding="utf8"))
    if (frozen["code"] != code or frozen["upstream_sha256"] != upstream_sha
            or frozen["source_sha256"] != digest(path / "source-fit.json")):
        raise ValueError("frozen inputs drifted")
    policies = ("static", "halving", "motif", "single_random", "shuffled") if frozen["smoke"] else POLICIES
    for name, config in frozen["configs"].items():
        rows = []
        for seed in frozen["seed_stream"]:
            if args.action == "evaluate":
                target = held_out(name, seed, generator)
            rng = np.random.default_rng([seed, 77])
            for policy in rng.permutation(policies):
                directory = path / name / str(seed) / policy
                receipt = directory / "search.json"
                if args.action == "search":
                    if receipt.exists():
                        continue
                    directory.mkdir(parents=True, exist_ok=True)
                    # A killed process cannot reclaim its time on a restart.
                    marker = directory / "started.json"
                    if marker.exists():
                        row = {"seed": seed, "policy": policy, "cap": config["cap"],
                               "wall_seconds": config["cap"], "checkpoint": None,
                               "events": [], "candidate_steps": {}, "interrupted": True}
                    else:
                        started = perf_counter()
                        write(marker, {"cap": config["cap"]})
                        task = Task(name, seed, generator)
                        row = search(directory, task, policy, config, config["cap"], started)
                    write(receipt, {**row, "manifest": digest(manifest)})
                else:
                    row = json.loads(receipt.read_text(encoding="utf8"))
                    if row["manifest"] != digest(manifest):
                        raise ValueError("search receipt refers to another protocol")
                    checkpoint = row["checkpoint"]
                    if checkpoint and digest(directory / checkpoint["path"]) != checkpoint["sha256"]:
                        raise ValueError("checkpoint hash differs")
                    if args.action == "evaluate":
                        task = Task(name, seed, generator)
                        row["score"] = evaluate(directory, row, task, target)
                        rows.append(row)
            print(name, seed, args.action, flush=True)
        if args.action == "evaluate":
            write(path / f"{name}-results.json", {
                "manifest": digest(manifest), "rows": rows,
                "summary": summarize(rows, policies),
            })


if __name__ == "__main__":
    main()
