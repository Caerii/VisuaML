"""Measure drafting on one GGUF and one Prism build with decoding held fixed."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


PROMPTS = {
    "copy": "Copy the following sentence four times, on separate lines, without commentary: "
            "The shipment was received on Tuesday and logged in the inventory register.",
    "policy": "A policy allowed Alice to approve orders until June 1. Starting June 1, "
              "only the operations lead can approve orders over 300 dollars. "
              "On June 3 a worker requests approval for a 450-dollar order. "
              "Name the approver and explain the rule in at most three sentences.",
    "explanation": "Explain why a password manager helps ordinary people secure their accounts. "
                   "Write one paragraph of about 100 words, with concrete examples.",
}


def request(port, path, body=None, timeout=90):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(f"http://127.0.0.1:{port}/{path}", data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def wait_for_health(proc, port):
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"Prism server exited with {proc.returncode}; see stderr.")
        try:
            if request(port, "health", timeout=1).get("status") == "ok":
                return
        except URLError:
            time.sleep(0.25)
    raise TimeoutError("Prism server did not become healthy")


def trial(server, model, folder, port, label, draft, reverse):
    spec = (
        ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "0",
         "--spec-draft-p-min", "0"] if draft else ["--spec-type", "none"]
    )
    args = [
        str(server), "-m", str(model), "-ngl", "99", "-fa", "on", "-np", "1",
        "-c", "3072", "--host", "127.0.0.1", "--port", str(port), *spec,
    ]
    base = {"temperature": 0, "seed": 2026, "n_predict": 128, "cache_prompt": False}
    start = time.perf_counter()
    with (folder / f"{label}.stdout").open("wb") as stdout, (
        folder / f"{label}.stderr"
    ).open("wb") as stderr:
        proc = subprocess.Popen(
            args, cwd=server.parent, stdout=stdout, stderr=stderr,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            wait_for_health(proc, port)
            load_seconds = time.perf_counter() - start
            request(port, "completion", {**base, "prompt": "Warm up. One plus one equals", "n_predict": 12})
            rows = []
            labels = list(PROMPTS)
            for name in reversed(labels) if reverse else labels:
                messages = [{"role": "user", "content": PROMPTS[name]}]
                prompt = request(port, "apply-template", {
                    "messages": messages, "chat_template_kwargs": {"enable_thinking": False},
                })["prompt"]
                t = time.perf_counter()
                resp = request(port, "completion", {**base, "prompt": prompt})
                rows.append({
                    "task": name, "wall_seconds": time.perf_counter() - t,
                    "text": resp["content"], "timings": resp["timings"],
                })
            return {"args": args, "draft": draft, "load_seconds": load_seconds, "rows": rows}
        finally:
            proc.terminate()
            proc.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18881)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))

    args.server, args.model = args.server.resolve(), args.model.resolve()
    rows = []
    for i, draft in enumerate((False, True, True, False)):
        label = f"{i + 1}-{'mtp' if draft else 'plain'}"
        print(label, flush=True)
        rows.append(trial(args.server, args.model, args.output, args.port, label, draft, i >= 2))
        (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
