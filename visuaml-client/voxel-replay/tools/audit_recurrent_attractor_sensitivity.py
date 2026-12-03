"""Compare gate switching and finite-time sensitivity to attractor admission."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

import bench_recurrent_attractors as bench
import evaluate_recurrent_gate_learning as learning


PROBES = 512
STEPS = 64


def audit(cell, schedule, probes):
    replay = bench.fused_replay(cell, schedule * bench.BURN_IN)
    states = replay(probes)
    width = states.shape[1]
    skip = np.asarray(cell.skip, dtype=np.float64)
    gates = np.asarray(cell.gates, dtype=np.float64)
    mix = np.asarray(cell.mix, dtype=np.float64)
    tangent = np.broadcast_to(np.eye(width), (len(states), width, width)).copy()
    gains = np.zeros(len(states))
    switches = np.zeros(len(states), dtype=int)
    bounded = np.max(np.abs(states), axis=1) <= 2.
    active_before = None
    direction = np.ones(width) / np.sqrt(width)
    derivative_error = None
    for step in range(STEPS):
        ctl = float(schedule[step % len(schedule)])
        neurons = states @ gates[:, :width].T + ctl * gates[:, -2] + gates[:, -1]
        active = neurons > 0
        if active_before is not None:
            switches += np.any(active_before != active, axis=1)
        active_before = active
        jac = skip[:, :width] + (mix[None, :, :] * active[:, None, :]) @ gates[:, :width]
        if step == 0:
            # Only compare where the small perturbation keeps the gate pattern.
            delta = (1e-7 * (1. + np.max(np.abs(states), axis=1)))[:, None]
            shift = delta * (gates[:, :width] @ direction)
            safe = np.all(np.abs(neurons) > np.abs(shift), axis=1)
            if not safe.any():
                raise AssertionError("No smooth probes for the derivative cross-check.")
            one = bench.fused_replay(cell, (ctl,))
            measured = (one(states[safe] + delta[safe] * direction) - one(states[safe])) / delta[safe]
            derivative_error = float(np.max(np.abs(measured - jac[safe] @ direction)))
            if derivative_error > 1e-6:
                raise AssertionError(f"Jacobian disagreement on smooth finite differences: {derivative_error:g}")
        tangent = jac @ tangent
        scale = np.linalg.norm(tangent, axis=(1, 2))
        scale = np.maximum(scale, np.finfo(np.float64).tiny)
        tangent /= scale[:, None, None]
        gains += np.log(scale)
        states = states @ skip[:, :width].T + ctl * skip[:, -2] + skip[:, -1] + np.maximum(neurons, 0.) @ mix.T
        bounded &= np.max(np.abs(states), axis=1) <= 2.
    singular_values = np.linalg.svd(tangent, compute_uv=False)
    log_gain = (gains + np.log(np.maximum(singular_values[:, 0], np.finfo(np.float64).tiny))) / STEPS
    return {"median_log_gain_per_step": float(np.median(log_gain)),
            "positive_gain_share": float(np.mean(log_gain > 0.)),
            "median_switch_share": float(np.median(switches / (STEPS - 1))),
            "bounded_probes": int(bounded.sum()),
            "bounded_median_log_gain_per_step": float(np.median(log_gain[bounded])) if bounded.any() else None,
            "bounded_median_switch_share": float(np.median(switches[bounded] / (STEPS - 1))) if bounded.any() else None,
            "max_terminal_abs": float(np.max(np.abs(states))), "derivative_crosscheck_error": derivative_error}


def run(prior):
    receipt = json.loads(prior)
    torch.set_num_threads(2)
    rng = np.random.default_rng(62151)
    probes = rng.random((PROBES, 2))
    prior_outcomes = {(r["family"], r["seed"], r["schedule"]): r["status"] for r in receipt["rows"]
                      if r["training"] == "centered" and r["width"] == 4}
    rows = []
    for family in ("contracting", "folding"):
        for seed in (None, *learning.SEEDS):
            if seed is None:
                cell = learning.teacher_cell(family)
            else:
                model, _, _ = learning.train(family, 4, seed, "centered")
                cell = model.exact()
            for name, controls in bench.SCHEDULES.items():
                rows.append({"family": family, "seed": seed, "schedule": name,
                             "certificate": prior_outcomes.get((family, seed, name)),
                             **audit(cell, controls, probes)})
    return {"format": "visuaml-recurrent-attractor-sensitivity-v1", "prior_sha256": sha256(prior).hexdigest(),
            "hashes": {Path(file).name: sha256(Path(file).read_bytes()).hexdigest()
                       for file in (__file__, bench.__file__, learning.__file__)},
            "probes": PROBES, "steps": STEPS, "burn_in_blocks": bench.BURN_IN, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = run(args.prior.read_bytes())
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
