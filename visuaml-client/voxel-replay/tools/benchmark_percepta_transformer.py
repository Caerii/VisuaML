"""Compare upstream transformer inference with exact projection and head optimizations.

Run on Linux with the upstream checkout, its model.bin, GCC, patch and a
WebAssembly-capable clang + lld. No upstream working files are modified.
"""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
from subprocess import run
import sys
from time import perf_counter

UPSTREAM_REVISION = "f13a48f90aa8655f1bcc18c0dcc584f5665702d1"
TOOLS = Path(__file__).resolve().parent
PASS_LINE = r"^.*: PASS\s+(\d+) tok, (\d+) ops in ([\d.]+)s \((\d+) tok/s\)$"


def checked(command, **kwargs):
    return run(command, check=True, **kwargs)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def trace_size(path):
    count = 0
    last = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            tokens = line.split()
            if tokens:
                count += len(tokens)
                last = tokens[-1]
    return count, last


def compile_engines(upstream, out):
    source_path = "transformer_vm/model/transformer.cpp"
    source = out / "transformer-baseline.cpp"
    source.write_bytes(checked(
        ["git", "-C", upstream, "show", f"{UPSTREAM_REVISION}:{source_path}"],
        stdout=-1,
    ).stdout)
    sparse = out / "transformer-sparse.cpp"
    checked(["patch", "--silent", "--output", sparse, source, TOOLS / "percepta_sparse_projections.patch"])
    for name, source in (("baseline", source), ("sparse", sparse)):
        checked([
            "g++", "-std=c++17", "-O3", "-ffp-contract=off", "-I",
            upstream / "transformer_vm/attention", source, "-o", out / f"transformer-{name}",
        ])


def prepare_programs(upstream, out, puzzle_ids):
    env = dict(os.environ, PYTHONPATH=str(upstream))
    evidence_file = TOOLS.parents[1] / "src/platform/sudokuEvidence.json"
    puzzles = {puzzle["id"]: puzzle for puzzle in json.loads(evidence_file.read_text())["puzzles"]}
    source = out / "sudoku.c"
    shutil.copyfile(upstream / "transformer_vm/examples/sudoku.c", source)
    checked([
        sys.executable, "-c",
        "from transformer_vm.compilation.compile_wasm import compile_c_to_wasm; compile_c_to_wasm('sudoku.c')",
    ], cwd=out, env=env)
    wasm = out / "sudoku.wasm"
    for puzzle_id in puzzle_ids:
        program = out / f"{puzzle_id}.txt"
        checked([
            sys.executable, "-m", "transformer_vm.compilation.compile_wasm", wasm,
            "--args", puzzles[puzzle_id]["givens"], "-o", program.with_suffix(""),
        ], cwd=out, env=env)
        checked([sys.executable, "-m", "transformer_vm.wasm.reference", program], cwd=out, env=env)
    return puzzles, wasm


def verify_and_measure(executable, weights, program, tokens, expected_grid, log_path):
    start = perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        checked([executable, weights, program], stdout=log, stderr=log, text=True)
    elapsed = perf_counter() - start
    output = log_path.read_text(encoding="utf-8")
    passed = re.search(PASS_LINE, output, re.MULTILINE)
    if passed is None or int(passed[1]) != tokens:
        raise RuntimeError(f"Transformer failed full token equality. See {log_path}")
    if not re.search(rf"^{expected_grid}$", output, re.MULTILINE):
        raise RuntimeError(f"Transformer output differs from the verified Sudoku solution. See {log_path}")
    return {
        "instructions": int(passed[2]),
        "prefill_and_decode_seconds": float(passed[3]),
        "tokens_per_second_including_prefix": int(passed[4]),
        "process_wall_seconds": elapsed,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--puzzle", choices=["classic", "escargot"], nargs="+", default=["classic", "escargot"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cpu", type=int, default=None, help="Pin both engines to one Linux logical CPU")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    upstream, weights, out = (path.resolve() for path in (args.upstream, args.weights, args.out))
    rev = checked(["git", "-C", upstream, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    diff = checked([
        "git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", "-C", upstream,
        "status", "--porcelain", "--untracked-files=no",
    ], capture_output=True, text=True)
    if rev != UPSTREAM_REVISION or diff.stdout:
        parser.error(f"Expected a clean tracked checkout at {UPSTREAM_REVISION}")
    if not weights.is_file():
        parser.error("Build the universal weights before running this benchmark")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    out.mkdir(parents=True, exist_ok=False)
    compile_engines(upstream, out)
    puzzles, wasm = prepare_programs(upstream, out, args.puzzle)
    result = {
        "upstream_revision": rev,
        "compiler": checked(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "weights_sha256": digest(weights),
        "sudoku_wasm_sha256": digest(wasm),
        "puzzles": {},
    }
    for puzzle in args.puzzle:
        program = out / f"{puzzle}.txt"
        reference = out / f"{puzzle}_ref.txt"
        token_count, last = trace_size(reference)
        if last != "halt":
            raise RuntimeError(f"Reference failed to reach halt for {puzzle}")
        arms = ("baseline", "sparse")
        pairs = []
        for round_index in range(args.rounds):
            pair = {}
            for arm in (arms if round_index % 2 == 0 else arms[::-1]):
                print(f"{puzzle}, pair {round_index + 1}, {arm}", flush=True)
                pair[arm] = verify_and_measure(
                    out / f"transformer-{arm}", weights, program, token_count, puzzles[puzzle]["grid"],
                    out / f"{puzzle}-{round_index + 1}-{arm}.log",
                )
            pairs.append(pair)
        result["puzzles"][puzzle] = {
            "total_tokens": token_count,
            "prefix_tokens": trace_size(program)[0],
            "reference_sha256": digest(reference),
            "pairs": pairs,
            "median_paired_speedup": median(
                pair["sparse"]["tokens_per_second_including_prefix"] /
                pair["baseline"]["tokens_per_second_including_prefix"]
                for pair in pairs
            ),
        }
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
