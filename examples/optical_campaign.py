"""Measure deterministic optical affine fixtures using Torch and an optional adapter."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from visuaml.computation import LIMIT, affine_example, import_linear


def fixtures():
    generator = np.random.default_rng(46)
    for n in (2, 4, 8, 16, 32, 64):
        yield f"permutation-{n}", np.eye(n)[generator.permutation(n)]
        yield f"dense-orthogonal-{n}", np.linalg.qr(generator.normal(size=(n, n)))[0]
    for rows, columns in ((4, 4), (8, 16), (16, 8), (32, 64)):
        yield f"dense-{rows}x{columns}", generator.normal(scale=0.25, size=(rows, columns))


def run(adapter):
    requests = []
    rows = []
    for label, w in fixtures():
        layer = nn.Linear(w.shape[1], w.shape[0], dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w))
            layer.bias.copy_(torch.linspace(-0.125, 0.125, w.shape[0], dtype=torch.float64))
        source = import_linear(layer, label)
        start = perf_counter_ns()
        plan = source.compile_optical()
        factor_ns = perf_counter_ns() - start
        handoff = plan.handoff()
        requests.append(handoff)
        receipt = plan.verify_basis()
        sample = tuple(np.linspace(-1, 1, w.shape[1]).tolist())
        perturbed = plan.compare(sample, 0.05)
        if not receipt["passed"] or perturbed["observed_l2_error"] > perturbed["gain_l2_bound"] + LIMIT:
            raise RuntimeError(f"Failed numerical comparison for {label}")
        rows.append({
            "case": label, "shape": list(w.shape), "modes": plan.modes, "svd_ns": factor_ns,
            "encoded_bytes": len(json.dumps(handoff, separators=(",", ":")).encode()),
            "stages": ["input unitary", "diagonal gain", "output unitary", "electronic bias"],
            "plan_id": handoff["plan_id"], "basis": receipt,
            "perturbed_l2_error": perturbed["observed_l2_error"], "gain_l2_bound": perturbed["gain_l2_bound"],
        })
    plan = affine_example().compile_optical()
    edited = plan.with_bias(tuple(value + 0.25 for value in plan.computation.bias))
    if not edited.verify_basis()["passed"] or plan.handoff()["plan_id"] == edited.handoff()["plan_id"]:
        raise RuntimeError("Failed bias-only edit")
    requests.extend((plan.handoff(), edited.handoff()))
    adapter_results = None
    if adapter:
        completed = subprocess.run(adapter, input=json.dumps(requests, allow_nan=False), capture_output=True,
                                   text=True, timeout=180)
        if completed.returncode:
            raise RuntimeError(f"Optical adapter failed with status {completed.returncode}: {completed.stderr.strip()}")
        adapter_results = json.loads(completed.stdout)
        if [result["plan_id"] for result in adapter_results] != [request["plan_id"] for request in requests]:
            raise RuntimeError("Adapter results did not bind to the plans")
        original, revised = adapter_results[-2:]
        if revised["added_nodes"] != 0 or any(original[name] != revised[name] for name in ("input_node", "output_node")):
            raise RuntimeError("Bias-only edit rebuilt unitary DAG nodes")
    return {
        "schema": "visuaml.optical-affine-campaign.v1", "numpy_version": np.__version__,
        "torch_version": torch.__version__, "scope": "CPU nominal simulation and common gain perturbation",
        "cases": rows, "bias_edit": {"original": requests[-2]["plan_id"], "edited": requests[-1]["plan_id"]},
        "optional_llpp": adapter_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", help="Local command that accepts a JSON array of v2 handoffs on stdin")
    args = parser.parse_args()
    result = run(shlex.split(args.adapter) if args.adapter else None)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(len(result["cases"]), "structured, dense and rectangular cases verified")


if __name__ == "__main__":
    main()
