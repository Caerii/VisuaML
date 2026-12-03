"""Isolate the output effects and cost of batching after cold prompt processing."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch

from bench_qwen35_decode_throughput import cold_pipeline, decode_shared, generate, prepare_inputs
from bench_qwen_recall_evaluation import timed
from bench_qwen_recall_shortlist import concatenate
from trace_qwen_memory_edit import Experiment


def cold_then_batch(exp, requests, steps):
    outputs = [exp.step([tokens]) for tokens in requests]
    logits = torch.cat([output.logits for output in outputs])
    cache = concatenate(exp, [output.past_key_values for output in outputs])
    return generate(exp, logits, cache, steps)


@torch.inference_mode()
def run(checkpoint, device):
    torch.set_num_threads(4)
    exp = Experiment(checkpoint, device)
    full, _, _ = prepare_inputs(exp)
    paths = {"cold_serial": cold_pipeline, "cold_then_batch": cold_then_batch}
    prepared = [exp.step([tokens]) for tokens in full]
    for width in (1, 4):
        decode_shared(exp, prepared, 3, width)
    del prepared
    samples = {name: [] for name in paths}
    outputs = {}
    for order in (tuple(paths), tuple(reversed(paths))):
        for name in order:
            tokens, duration = timed(exp.device, lambda: paths[name](exp, full, 24))
            if name in outputs and tokens != outputs[name]:
                raise RuntimeError(f"Output changed between {name} repetitions.")
            samples[name].append(duration)
            outputs[name] = tokens
    reference = outputs["cold_serial"]
    batched = outputs["cold_then_batch"]
    return {"checkpoint": checkpoint.name, "torch": torch.__version__,
            "samples_seconds": samples, "median_seconds": {name: median(values) for name, values in samples.items()},
            "match_count": sum(a == b for a, b in zip(reference, batched, strict=True)), "outputs": outputs,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(args.checkpoint, args.device)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    print({key: result[key] for key in ("median_seconds", "match_count")})
