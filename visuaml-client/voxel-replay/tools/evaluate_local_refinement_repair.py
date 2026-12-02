"""Replay native workflow transitions under checked contracts and injected faults."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess

VOXEL = Path(__file__).resolve().parents[1]
REPO = VOXEL.parents[1]
OUT = VOXEL / "evidence" / "local-refinement-repair.json"
SOURCE = VOXEL / "evidence" / "local-continual-typed-workflow.json"
PIN = "ec23f235b9b8beedacdf1e259b3a3fb1d710c65d"
MODULES = ("queue", "dispatch", "seal")
MODES = ("type-only", "contract-stop", "selective-repair", "full-restart")


def load_source():
    pinned = subprocess.check_output(
        ["git", "show", f"{PIN}:{SOURCE.relative_to(REPO).as_posix()}"], cwd=REPO
    )
    assert SOURCE.read_bytes().replace(b"\r\n", b"\n") == pinned
    return json.loads(pinned), sha256(pinned).hexdigest()


def book(rows):
    contracts = [dict() for _ in MODULES]
    native = [dict() for _ in MODULES]
    for row in rows:
        for stage, step in enumerate(row):
            old, expected, token = (step[k] for k in ("input", "expected", "native"))
            if old in contracts[stage]:
                assert contracts[stage][old] == expected and native[stage][old] == token
            contracts[stage][old] = expected
            native[stage][old] = token
    domains = [set(contracts[0]), *(set(c.values()) for c in contracts)]
    assert all(len(g) == 3 for g in domains)
    assert len(set.union(*domains)) == 12
    assert all(domains[i] == set(c) for i, c in enumerate(contracts))
    return contracts, native, domains


def faults():
    yield "clean", {}
    for stage, kind in itertools.product(range(3), ("wrong-value", "wrong-type")):
        yield f"{kind}-{stage}", {stage: (kind, False)}
    yield "two-faults", {0: ("wrong-value", False), 2: ("wrong-type", False)}
    yield "persistent-value", {1: ("wrong-value", True)}


def replay(start, contract, native, domains, fault, mode):
    calls = Counter()
    trace = []
    restarts = 0
    prefix_reused = 0
    first_bad = None
    value = start
    stage = 0

    def query(step, item):
        calls[f"queries-{step}"] += 1
        result = native[step][item]
        raw = fault.get(step)
        if raw and (raw[1] or calls[f"queries-{step}"] == 1):
            kind, _ = raw
            if kind == "wrong-type":
                return min(domains[0]), kind
            permitted = sorted(domains[step + 1] - {contract[step][item]})
            return permitted[0], kind
        return result, None

    def checked(step, item, proposed):
        if proposed not in domains[step + 1]:
            return False
        if mode == "type-only":
            return True
        calls["relation_checks"] += 1
        return proposed == contract[step][item]

    while stage < len(MODULES):
        item = value
        proposed, injected = query(stage, item)
        accepted = checked(stage, item, proposed)
        trace.append(
            {
                "stage": stage,
                "module": MODULES[stage],
                "input": item,
                "proposed": proposed,
                "accepted": accepted,
                "fault": injected,
                "origin": "native-receipt",
            }
        )
        if not accepted:
            if first_bad is None:
                first_bad = stage
            if mode == "selective-repair":
                prefix_reused += stage
                proposed, injected = query(stage, item)
                accepted = checked(stage, item, proposed)
                trace.append(
                    {
                        "stage": stage,
                        "module": MODULES[stage],
                        "input": item,
                        "proposed": proposed,
                        "accepted": accepted,
                        "fault": injected,
                        "origin": "local-retry",
                    }
                )
                if not accepted:
                    calls["fallback_calls"] += 1
                    proposed = contract[stage][item]
                    assert checked(stage, item, proposed)
                    trace.append(
                        {
                            "stage": stage,
                            "module": MODULES[stage],
                            "input": item,
                            "proposed": proposed,
                            "accepted": True,
                            "fault": None,
                            "origin": "declared-map",
                        }
                    )
            elif mode == "full-restart" and restarts < 2:
                restarts += 1
                value, stage = start, 0
                continue
            else:
                return record(None, first_bad, calls, restarts, prefix_reused, trace)
        value = proposed
        stage += 1
    return record(value, first_bad, calls, restarts, prefix_reused, trace)


def record(value, first_bad, calls, restarts, prefix_reused, trace):
    return {
        "output": value,
        "first_failed_contract": first_bad,
        "native_calls": sum(calls[f"queries-{i}"] for i in range(3)),
        "relation_checks": calls["relation_checks"],
        "fallback_calls": calls["fallback_calls"],
        "restarts": restarts,
        "validated_prefix_steps_reused": prefix_reused,
        "trace": trace,
    }


def evaluate(model):
    suites = [
        x["arms"]["typed"]["cases"] for x in model["workflows"] if x["goal"] == [0, 3]
    ]
    scores = {m: Counter() for m in MODES}
    cases = []
    for form, rows in enumerate(suites):
        contracts, native, domains = book(rows)
        for name, injected in faults():
            for start in sorted(domains[0]):
                expected = contracts[2][contracts[1][contracts[0][start]]]
                arms = {
                    mode: replay(start, contracts, native, domains, injected, mode)
                    for mode in MODES
                }
                for mode, result in arms.items():
                    score = scores[mode]
                    score["total"] += 1
                    score["correct"] += result["output"] == expected
                    score["incorrect_returned"] += (
                        result["output"] is not None and result["output"] != expected
                    )
                    score["abstained"] += result["output"] is None
                    score["native_calls"] += result["native_calls"]
                    score["relation_checks"] += result["relation_checks"]
                    score["fallback_calls"] += result["fallback_calls"]
                    if injected:
                        score["localized_first"] += result[
                            "first_failed_contract"
                        ] == min(injected)
                assert arms["selective-repair"]["output"] == expected
                if injected:
                    assert arms["selective-repair"]["first_failed_contract"] == min(
                        injected
                    )
                cases.append(
                    {
                        "form": form,
                        "faults": injected,
                        "name": name,
                        "input": start,
                        "expected": expected,
                        "arms": arms,
                    }
                )
    return {"revision": model["revision"], "summary": scores, "cases": cases}


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    source, digest = load_source()
    models = {k: evaluate(v) for k, v in source["models"].items()}
    for alias, row in models.items():
        print(alias, row["summary"])
    data = (
        json.dumps(
            {
                "format": "visuaml-refinement-repair-v1",
                "source": PIN,
                "source_sha256": digest,
                "models": models,
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced verified workflow repair and all fault traces.")


if __name__ == "__main__":
    main()
