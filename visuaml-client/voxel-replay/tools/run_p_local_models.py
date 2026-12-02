"""Run the installed policy benchmark models sequentially on the local GPU."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from urllib.request import Request, urlopen


def invoke(*args, timeout=75):
    try:
        return subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            args, 124, "", f"command timed out after {timeout} seconds"
        )


def json_output(*args):
    result = invoke(*args)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return json.loads(result.stdout)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def trial(root, backend, model, calibration):
    runner = Path(__file__).with_name("evaluate_p_policy.py")
    return subprocess.run(
        [
            sys.executable,
            str(runner),
            str(root),
            "--backend",
            backend,
            "--model",
            model,
            "--calibration",
            str(calibration),
        ],
        check=False,
    ).returncode


def unload_ollama(model):
    data = json.dumps({"model": model, "keep_alive": 0, "stream": False}).encode()
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data,
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        response.read()


def ollama_models(root, calibration):
    for name in ("gemma3:4b", "llama3.2:3b"):
        folder = root / ("ollama-" + name.replace(":", "-"))
        folder.mkdir(exist_ok=True)
        if (folder / "results.json").exists():
            continue
        print("Starting Ollama", name, flush=True)
        try:
            code = trial(folder, "ollama", name, calibration)
            write(
                folder / "runtime.json",
                {
                    "backend": "ollama",
                    "checkpoint": name,
                    "exit": code,
                    "residency": invoke("ollama", "ps").stdout,
                },
            )
        finally:
            unload_ollama(name)


def lmstudio_models(root, calibration):
    if json_output("lms", "ps", "--json"):
        raise RuntimeError("An unrelated model is already loaded in LM Studio")
    inventory = json_output("lms", "ls", "--json")
    write(root / "lmstudio-inventory.json", inventory)
    server = invoke("lms", "server", "status")
    started_server = "not running" in (server.stdout + server.stderr)
    if started_server:
        result = invoke(
            "lms", "server", "start", "--port", "1234", "--bind", "127.0.0.1"
        )
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
    try:
        eligible = (
            m
            for m in inventory
            if m["type"] == "llm" and "embeddings" not in m["modelKey"]
        )
        for model in sorted(eligible, key=lambda m: m["sizeBytes"]):
            key = model.get("selectedVariant") or model["modelKey"]
            slug = re.sub(r"[^a-zA-Z0-9-]+", "-", model["modelKey"])
            alias = "policy-" + slug
            folder = root / ("lms-" + slug)
            folder.mkdir(exist_ok=True)
            if (folder / "results.json").exists():
                continue
            runtime = folder / "runtime.json"
            gpu = invoke(
                "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
            )
            free = int(gpu.stdout.splitlines()[0])
            info = {
                "backend": "lmstudio",
                "checkpoint": key,
                "file": model["path"],
                "free_mib": free,
            }
            if model["sizeBytes"] / 2**20 > free:
                write(runtime, {**info, "status": "skipped_gpu_memory"})
                continue
            common = (
                "lms",
                "load",
                model["modelKey"],
                "--gpu",
                "max",
                "--context-length",
                "3072",
            )
            estimate = invoke(*common, "--estimate-only", "-y", timeout=20)
            info["estimate"] = estimate.stdout + estimate.stderr
            predicted = re.search(
                r"Estimated GPU Memory:\s+([\d.]+) GiB", info["estimate"]
            )
            if predicted and float(predicted.group(1)) * 1024 + 128 > free:
                write(runtime, {**info, "status": "skipped_gpu_estimate"})
                continue
            print("Starting LM Studio", key, flush=True)
            start = perf_counter()
            load = invoke(*common, "--parallel", "1", "--identifier", alias, "-y")
            info.update(
                load_seconds=perf_counter() - start,
                output=load.stdout + load.stderr,
                alias=alias,
            )
            if load.returncode:
                write(runtime, {**info, "status": "load_failed"})
                continue
            try:
                info["residency"] = json_output("lms", "ps", "--json")
                write(runtime, {**info, "status": "running"})
                code = trial(folder, "lmstudio", alias, calibration)
                write(runtime, {**info, "status": "finished", "exit": code})
            finally:
                invoke("lms", "unload", alias)
    finally:
        if started_server:
            invoke("lms", "server", "stop")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("calibration", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    # The primary run has already been saved before this suite starts.
    if not args.calibration.with_name("results.json").exists():
        raise ValueError("finish the primary Qwen run before starting the model suite")
    write(
        args.directory / "ollama-inventory.json",
        {"models": invoke("ollama", "list").stdout},
    )
    unload_ollama("qwen3:4b")
    ollama_models(args.directory, args.calibration)
    lmstudio_models(args.directory, args.calibration)
