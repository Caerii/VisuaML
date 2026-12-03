"""Compare batched WASM execution and restore versioned weights in a new process."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import wasmtime

from bench_wasm_hypernetwork import candidate_arguments, challenge, decision, resolve_scores
from evaluate_p_policy import score
from versioned_policy_cases import CONFIRMATION, suite
from visuaml.fast_weights.snapshots import StaleSnapshotError, read_snapshot, write_snapshot
from wasm_policy_program import ARGS, BOOSTS, WasmRanker, encode, known_cases, rank_reference


MAX_RECORDS = 256
RECORD_BYTES = 4 * len(ARGS)
RESULT_ADDRESS = MAX_RECORDS * RECORD_BYTES
ABI = "wasm-policy-rank-i32-v1"


class BatchRanker:
    """Call the same generated rank function once per row inside one trusted WASM loop."""
    def __init__(self, wat):
        payload = wat.removesuffix(")\n").replace('(func (export "rank")', '(func $rank (export "rank")', 1)
        arguments = " ".join(f"(i32.load offset={4*i} (local.get $offset))" for i in range(len(ARGS)))
        batch = f"""
        (memory (export "memory") 1 1)
        (func (export "batch") (param $count i32) (local $i i32) (local $offset i32)
          (if (i32.gt_u (local.get $count) (i32.const {MAX_RECORDS})) (then unreachable))
          (block $done
            (loop $next
              (br_if $done (i32.ge_u (local.get $i) (local.get $count)))
              (local.set $offset (i32.mul (local.get $i) (i32.const {RECORD_BYTES})))
              (i32.store
                (i32.add (i32.const {RESULT_ADDRESS}) (i32.mul (local.get $i) (i32.const 4)))
                (call $rank {arguments}))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br $next))))
        )
        """
        engine = wasmtime.Engine()
        self.store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, payload + batch)
        exports = wasmtime.Instance(self.store, module, []).exports(self.store)
        self.memory, self.batch = exports["memory"], exports["batch"]

    def __call__(self, rows):
        rows = list(rows)
        count = len(rows)
        if count > MAX_RECORDS or any(len(row) != len(ARGS) for row in rows):
            raise ValueError(f"Expected at most {MAX_RECORDS} rows of {len(ARGS)} arguments.")
        if not count:
            return ()
        data = struct.pack(f"<{count * len(ARGS)}i", *(value for row in rows for value in row))
        self.memory.write(self.store, data)
        self.batch(self.store, count)
        raw = self.memory.read(self.store, RESULT_ADDRESS, RESULT_ADDRESS + count * 4)
        return struct.unpack(f"<{count}i", raw)


def batch_decision(case, ranker, boost):
    return resolve_scores(case, ranker(candidate_arguments(case, boost)))


def restore(path, identity, version):
    arrays, _ = read_snapshot(path, checkpoint_id=identity, tokenizer_id=ABI, request_version=version)
    if arrays.keys() != {"boost"} or arrays["boost"].shape != (1,) or arrays["boost"].dtype != np.int32:
        raise ValueError("Invalid persisted ranker weight.")
    boost = int(arrays["boost"][0])
    if boost not in BOOSTS:
        raise ValueError("Unknown persisted ranker weight.")
    return boost


def restore_run(wat, state):
    ident = sha256(wat.encode()).hexdigest()
    ranker = BatchRanker(wat)
    root = Path(state["root"])
    checks = []
    start = perf_counter()
    for patch in state["reads"]:
        version = patch["version"]
        before = restore(root / f"{version}.vms", ident, version)
        case = challenge(Random(patch["seed"]), version, patch["gap"], before)
        prediction = batch_decision(case, ranker, before)
        checks.append({"version": version, "boost": before, "prediction": prediction})
    try:
        restore(root / "0.vms", ident, 1)
    except StaleSnapshotError:
        stale_rejected = True
    else:
        stale_rejected = False
    return {"reads": checks, "restore_and_read_seconds": perf_counter() - start, "stale_rejected": stale_rejected}


def run(wat, adaptation):
    start = perf_counter()
    batch = BatchRanker(wat)
    batch_compile = perf_counter() - start
    scalar = WasmRanker(wat)
    validation = list(known_cases())
    for i in range(0, len(validation), MAX_RECORDS):
        chunk = validation[i:i+MAX_RECORDS]
        assert batch(chunk) == tuple(rank_reference(*row) for row in chunk)
    methods = {"scalar": lambda case: decision(case, scalar, BOOSTS[-1]),
               "batch": lambda case: batch_decision(case, batch, BOOSTS[-1]),
               "resolver": lambda case: decision(case, rank_reference, BOOSTS[-1])}
    corpus = suite(CONFIRMATION, True)
    samples = {key: [] for key in methods}
    rng = Random(32448)
    for _ in range(20):
        order = list(methods)
        rng.shuffle(order)
        for key in order:
            start = perf_counter()
            answers = [methods[key](case) for case in corpus]
            samples[key].append(perf_counter() - start)
            expected = [methods["resolver"](case) for case in corpus]
            assert answers == expected
    identity = sha256(wat.encode()).hexdigest()
    with TemporaryDirectory(prefix="visuaml-wasm-weights-") as tmp:
        root = Path(tmp)
        reads = []
        before = []
        start = perf_counter()
        storage = 0
        for episode in adaptation:
            version = episode["episode"]
            weight = episode["generated_boost"]
            path = root / f"{version}.vms"
            write_snapshot(path, {"boost": np.array([weight], dtype=np.int32)}, checkpoint_id=identity,
                           tokenizer_id=ABI, request_version=version)
            storage += path.stat().st_size
            # After each new admission, revisit an older version as a fresh request.
            for index in (version, version // 2):
                item = adaptation[index]
                seed = 87021 + len(reads)
                gap = rng.randint(1, 167)
                case = challenge(Random(seed), index, gap, item["expected_boost"])
                reads.append({"version": index, "seed": seed, "gap": gap})
                before.append({"version": index, "boost": item["generated_boost"],
                               "prediction": batch_decision(case, batch, item["generated_boost"])})
                assert score(before[-1]["prediction"], case)["joint"]
        write_and_read = perf_counter() - start
        payload = json.dumps({"wat": wat, "root": tmp, "reads": reads})
        start = perf_counter()
        child = subprocess.run([sys.executable, "-B", __file__, "--restore"], input=payload,
                               encoding="utf8", capture_output=True, check=True, timeout=60)
        cold_child = perf_counter() - start
        recovered = json.loads(child.stdout)
        assert recovered["stale_rejected"] and recovered["reads"] == before
    return {"wat_sha256": identity, "validation_cases": len(validation), "batch_compile_seconds": batch_compile,
            "queries_per_sample": len(corpus), "samples": samples,
            "median_seconds": {k: median(v) for k, v in samples.items()},
            "snapshots": {"bytes": storage, "versions": len(adaptation), "fresh_reads": len(reads),
                          "older_version_reads": sum(i > 0 for i in range(len(adaptation))),
                          "write_and_read_seconds": write_and_read, "cold_process_seconds": cold_child,
                          "restore_and_read_seconds": recovered["restore_and_read_seconds"],
                          "stale_version_rejected": recovered["stale_rejected"]}}


if __name__ == "__main__":
    if sys.argv[1:] == ["--restore"]:
        message = json.load(sys.stdin)
        print(json.dumps(restore_run(message["wat"], message), allow_nan=False))
    else:
        parser = ArgumentParser(description=__doc__)
        parser.add_argument("program", type=Path)
        parser.add_argument("adaptation", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args()
        program = json.loads(args.program.read_bytes())
        adaptation_run = json.loads(args.adaptation.read_bytes())
        wat = encode(program["expression"])
        if sha256(wat.encode()).hexdigest() != adaptation_run["program_sha256"]:
            raise SystemExit("Program and adaptation receipt do not match.")
        args.output.write_text(json.dumps(run(wat, adaptation_run["adaptation"]), indent=2,
                                          allow_nan=False) + "\n", encoding="utf8")
