"""Compare chunked and serial native verification on the fixed own route."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from audit_qwen_gate_curvature import chunked_verify
from bench_qwen_recall_evaluation import timed
from bench_qwen_transfer_gate import all_exact, basis, condition, patch, stage_verify
from qualify_local_archive_transfer import CausalLM
from qualify_stable_archive_tail import stable_condition
from trace_qwen_memory_edit import Experiment


def token_readbacks(reads):
    return {mode: {cue: item["tokens"] for cue, item in reads[mode].items()} for mode in ("native", "audit")}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    source = args.receipt.read_bytes()
    prior = json.loads(source)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the prospective experiment.")
    if prior["full_attention"]:
        exp = CausalLM(args.checkpoint)
        exp.device = torch.device(args.device)
        exp.model.to(exp.device)
        layers = list(range(exp.model.config.num_hidden_layers))
        prepare = stable_condition
    else:
        exp = Experiment(args.checkpoint, args.device)
        layers = [index for index, kind in enumerate(exp.model.config.text_config.layer_types)
                  if kind == "full_attention"]
        prepare = condition
    rows = []
    for row in prior["results"]:
        if "measurement" not in row:
            continue
        case = prepare(exp, prior["wordings"], row["entity"], row["old"], row["new"], row["archive"])
        caches = tuple(exp.prefill(ids) for ids in case["prefixes"])
        window = case["window"]
        original, left, right, direction, radius = basis(caches, layers, window)
        write = radius * (left @ direction @ right)

        def cache_for():
            return patch(exp, caches[0], original, layers, window, [write])

        callbacks = {"serial": lambda: stage_verify(exp, cache_for, case),
                     "chunked": lambda: chunked_verify(exp, cache_for, case)}
        order = ("chunked", "serial") if len(rows) % 2 else ("serial", "chunked")
        measured = {name: timed(exp.device, callbacks[name]) for name in order}
        serial, seconds = measured["serial"]
        chunked, chunk_seconds = measured["chunked"]
        archived = row["measurement"]["audit"]["own"]
        if any(serial[mode] != archived[mode] for mode in ("native", "audit")):
            raise RuntimeError(f"Serial recipient readback differs for {row['entity']}.")
        chunked_exact = bool(chunked["audit"]) and all_exact(chunked["audit"])
        same_tokens = token_readbacks(serial) == token_readbacks(chunked)
        rows.append({"entity": row["entity"], "serial_exact": serial["exact"], "chunked_exact": chunked_exact,
                     "same_tokens": same_tokens, "serial_seconds": seconds, "chunked_seconds": chunk_seconds,
                     "chunked": chunked})
        print(row["entity"], same_tokens, flush=True)
    return {"checkpoint": prior["checkpoint"], "device": str(exp.device),
            "source_sha256": sha256(source).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
