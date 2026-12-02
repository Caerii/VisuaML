"""Analyze direction-dependent retention and forecast it from a prefix only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fast_weight_math import update


def products(keys, gates, writes):
    eye = np.eye(keys.shape[-1])
    return np.asarray([a * (eye - b * np.outer(k, k)) for k, a, b in zip(keys, gates, writes)])


def cast_cache(state, mode):
    if mode == "float64":
        return state
    if mode == "bfloat16":
        return torch.from_numpy(state).to(torch.bfloat16).float().numpy().astype(np.float64)
    if mode == "float16":
        return state.astype(np.float16).astype(np.float64)
    levels = {"int8": 127, "int4": 7}[mode]
    scale = max(float(np.abs(state).max()), 1e-20) / levels
    return np.rint(state / scale) * scale


def replay(initial, keys, values, gates, writes, mode):
    steps, state = [], initial
    for k, v, a, b in zip(keys, values, gates, writes):
        out = update(state, k, v, a, b)
        steps.append(out)
        state = cast_cache(out, mode)
    return np.asarray(steps)


def trajectory(name, initial, native, keys, values, gates, writes, queries):
    ops = products(keys, gates, writes)
    start, end = len(keys) // 3, len(keys) - 1
    phi = np.eye(keys.shape[-1])
    for op in ops[start:end + 1]:
        phi = op @ phi
    spectrum = np.linalg.svd(phi, compute_uv=False)
    # A direction can be erased quickly even while orthogonal information
    # survives. Use the same observed write direction in each prefix.
    write_direction = keys[start].copy()
    write_direction /= max(np.linalg.norm(write_direction), 1e-15)
    alternative = queries[start] - (queries[start] @ write_direction) * write_direction
    alternative /= max(np.linalg.norm(alternative), 1e-15)
    amplitudes = np.column_stack((write_direction, alternative))
    retention_path = []
    for op in ops[start:end + 1]:
        amplitudes = op @ amplitudes
        retention_path.append(np.linalg.norm(amplitudes, axis=0))
    precision = {}
    wanted = np.einsum("ti,tiv->tv", queries, native)
    for mode in ("float64", "bfloat16", "float16", "int8", "int4"):
        states = replay(initial, keys, values, gates, writes, mode)
        measured = np.einsum("ti,tiv->tv", queries, states)
        precision[mode] = {
            "last_read_l2": float(np.linalg.norm(measured[-1] - wanted[-1])),
            "relative_read_rmse": float(np.linalg.norm(measured - wanted) / max(np.linalg.norm(wanted), 1e-15)),
        }

    forecasts = []
    for cut in range(4, len(keys) - 1, 4):
        # Evaluation directions come from the prefix. The predictors see no
        # future keys, gates, values, or target query.
        probes = np.stack([keys[0], keys[cut - 1], queries[cut - 1]]).T
        probes /= np.maximum(np.linalg.norm(probes, axis=0), 1e-15)
        mean_op = ops[:cut].mean(axis=0)
        last_overlap = (keys[cut - 1] @ probes) ** 2
        last_retention_approx = gates[cut - 1] * (1 - writes[cut - 1] * last_overlap)
        for horizon in (1, 4, 8):
            if cut + horizon > len(keys):
                continue
            actual = probes.copy()
            for op in ops[cut:cut + horizon]:
                actual = op @ actual
            observed = np.linalg.norm(actual, axis=0)
            forecasts.append({
                "cut": cut, "horizon": horizon, "actual": observed.tolist(),
                "no_decay": [1.0] * len(observed),
                "mean_scalar_gate": [float(np.mean(gates[:cut])**horizon)] * len(observed),
                "recent_scalar_gate": [float(gates[cut - 1]**horizon)] * len(observed),
                "recent_overlap": (last_retention_approx ** horizon).tolist(),
                "repeat_last_operator": np.linalg.norm(np.linalg.matrix_power(ops[cut - 1], horizon) @ probes, axis=0).tolist(),
                "mean_operator": np.linalg.norm(np.linalg.matrix_power(mean_op, horizon) @ probes, axis=0).tolist(),
            })
    return {
        "trace": name, "steps": len(keys), "spectrum_window": [start, end],
        "retention_spectrum": spectrum.tolist(), "retention_along_first_window_key": [float(r[0]) for r in retention_path],
        "retention_along_orthogonal_query": [float(r[1]) for r in retention_path],
        "precision": precision, "forecasts": forecasts,
    }


def run(path):
    with np.load(path, allow_pickle=False) as raw:
        labels = sorted(k.removesuffix("_pre") for k in raw.files if k.endswith("_pre"))
        rows = [
            trajectory(name, raw[f"{name}_pre"][0].astype(np.float64),
                       *(raw[f"{name}_{field}"].astype(np.float64)
                         for field in ("post", "key", "value", "retention", "strength", "query")))
            for name in labels
        ]
    return {"traces": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operands", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.operands), indent=2, allow_nan=False) + "\n", encoding="utf8")
