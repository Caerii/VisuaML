"""Reconstruct Prism GDN reads and cache updates from captured CUDA operands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from fast_weight_math import update
from probe_bonsai_memory import Prism, row_spans


TEXTS = (
    ("A red notebook was left beside the window.", 4),
    ("Maya signed the original rule. In the revised rule, Leo signs the delivery on Friday. The approver is", 14),
    ("In the archive the delivery code is red moon. " * 6 + " The original code is", 46),
)


def get_rows(blob, layers, num_layers, heads, width, head):
    conv, matrices, stride = row_spans(blob, layers, num_layers, heads, width)
    result = {}
    for i in layers:
        pos = matrices[i][0] + head * stride
        # GGML stores values contiguously by row of the transposed layout.
        matrix = np.frombuffer(blob, "<f4", count=width**2, offset=pos).reshape(width, width).T
        buffer = np.frombuffer(blob, "<f4", count=(conv[i][1] - conv[i][0]) // 4, offset=conv[i][0])
        result[i] = (matrix, buffer)
    return result


def run(args, engine, trace_path):
    count = engine._layers()
    interval = int(engine.metadata("qwen35.full_attention_interval"))
    heads = int(engine.metadata("qwen35.ssm.time_step_rank"))
    width = int(engine.metadata("qwen35.ssm.state_size"))
    layers = [i for i in range(count) if (i + 1) % interval]
    offsets = 0
    receipt, arrays = [], {}
    for run_idx, (text, start) in enumerate(TEXTS):
        tokens = engine.ids(text)
        _, before = engine.prefill(tokens[:start])
        offsets = trace_path.stat().st_size
        for pos, token in enumerate(tokens[start:start + 4], start):
            engine.decode([token])
            after = engine.snapshot(True)
            with trace_path.open("rb") as f:
                f.seek(offsets)
                captured = [json.loads(line) for line in f]
                offsets = f.tell()
            if len(captured) != len(layers):
                raise ValueError(f"Expected {len(layers)} GDN nodes, saw {[r['node'] for r in captured]}.")
            head = captured[0]["head"]
            pre = get_rows(before, layers, count, heads, width, head)
            post = get_rows(after, layers, count, heads, width, head)
            observed_layers = []
            for row in captured:
                match = re.fullmatch(r"q_conv_predelta[-_](\d+)", row["query_node"])
                if match is None or int(match[1]) not in pre:
                    raise ValueError(f"Could not identify layer from query {row['query_node']} in graph node {row['node']}.")
                layer = int(match[1])
                observed_layers.append(layer)
                k, v, q = (np.asarray(row[field]) for field in ("k", "v", "q"))
                g, beta = row["g"][0], row["beta"][0]
                if row["raw_gates"]:
                    g = row["a"][0] * np.logaddexp(0, g + row["dt_bias"][0])
                    beta = 1 / (1 + np.exp(-beta))
                decay = np.exp(g)
                previous, conv_before = pre[layer]
                expected, conv_after = post[layer]
                calculated = update(previous, k, v, decay, beta)
                predicted_read = (q @ calculated) / np.sqrt(width)
                state_error = float(np.max(np.abs(calculated - expected)))
                read_error = float(np.max(np.abs(predicted_read - row["read"])))
                receipt.append({
                    "case": run_idx, "token_position": pos, "context_tokens": len(tokens), "layer": layer,
                    "head": head, "state_max_abs": state_error, "read_max_abs": read_error,
                    "state_l2": float(np.linalg.norm(expected)), "read_l2": float(np.linalg.norm(row["read"])),
                    "raw_gates": bool(row["raw_gates"]),
                })
                if layer in (1, 16, 20, 29):
                    tag = f"run{run_idx}_t{pos}_l{layer}"
                    for name, arr in zip(("pre", "post", "conv_pre", "conv_post"),
                                         (previous, expected, conv_before, conv_after)):
                        arrays[f"{tag}_{name}"] = arr.copy()
            if sorted(observed_layers) != layers:
                raise ValueError(f"Graph layer mapping did not match GGUF metadata: {observed_layers}.")
            before = after
        print("Prism reconstructed", run_idx, flush=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    return {
        "checkpoint": args.checkpoint.name, "runtime": engine.version.strip(),
        "rows": receipt, "graph_trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bridge", "runtime", "checkpoint", "output"):
        parser.add_argument(key, type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    raw = args.output.with_suffix(".jsonl")
    os.environ["VISUAML_PRISM_GDN_CAPTURE"] = str(raw)
    engine = Prism(args.bridge, args.runtime, args.checkpoint)
    try:
        result = run(args, engine, raw)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    finally:
        engine.close()
