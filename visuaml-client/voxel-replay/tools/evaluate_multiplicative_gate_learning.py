"""Measure how the coordinates of a recovered gate affect its ability to learn."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from evaluate_coupled_motif_grammar import OUT as DISCOVERY, product_design
from evaluate_motif_grammar_expansion import ATOMS, name, scalar_reference

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "multiplicative-gate-learning.json"
)
STEPS = 1400
LR = 0.012
SEED_GAP = 0.015
PORT_LABELS = 8
TASKS = {
    "split": (0.28**2, 0.0),
    "near_split": (0.055**2, 0.0),
    "noisy_split": (0.28**2, 0.0015),
    "irreducible": (-0.07, 0.0),
}
ARMS = ("factor", "seeded_factor", "squared_gap")


def coefficients(parameters, squared, ports=False):
    direct, scale, center, gap = parameters.T
    s = gap if squared else gap**2
    values = (direct, scale * (center**2 - s), -2 * scale * center, scale)
    if ports:
        values += (scale * gap,)
    return np.stack(values, axis=1)


def gradients(parameters, loss_gradient, squared):
    _, scale, center, gap = parameters.T
    direct, constant, linear, quadratic = loss_gradient[:, :4].T
    s = gap if squared else gap**2
    g_s = -scale * constant
    result = np.stack(
        (
            direct,
            (center**2 - s) * constant - 2 * center * linear + quadratic,
            2 * scale * (center * constant - linear),
            g_s if squared else 2 * gap * g_s,
        ),
        axis=1,
    )
    if loss_gradient.shape[1] == 5:
        result[:, 1] += gap * loss_gradient[:, 4]
        result[:, 3] += scale * loss_gradient[:, 4]
    return result


def physical_spectrum(design, p, squared):
    _, scale, center, gap = p
    s = gap if squared else gap**2
    jacobian = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [
                0.0,
                center**2 - s,
                2 * scale * center,
                -scale if squared else -2 * scale * gap,
            ],
            [0.0, -2 * center, -2 * scale, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )
    return np.linalg.svd(design @ jacobian / np.sqrt(len(design)), compute_uv=False)


def discovered_pairs():
    receipt = json.loads(DISCOVERY.read_bytes())
    names = {name(i): i for i in range(len(ATOMS))}
    return tuple(
        sorted(
            {
                tuple(names[branch] for branch in found["atoms"])
                for case in receipt["cases"]
                if (found := case["runs"][0]["accepted"]) is not None
                and found["canonical_match"]
                and found["gate_kind"] == "real-affine-product"
            }
        )
    )


def example(indices, rng, shape):
    x = rng.uniform(-1.15, 1.15, shape)
    pair = np.prod([scalar_reference(ATOMS[i], (1.0, 0.0), x) for i in indices], axis=0)
    design = product_design(torch.from_numpy(x), indices).reshape(-1, 4)
    np.testing.assert_allclose(design[:, 1], pair.ravel(), atol=1e-14, rtol=1e-13)
    return design, x.ravel(), pair.ravel()


def teacher(x, pair, p, s):
    direct, scale, center = p
    return direct * x + scale * pair * ((x - center) ** 2 - s)


def port_design(x, pair, u, v):
    return np.stack((x, pair, pair * (u + v) / 2, pair * u * v, pair * (u - v)), axis=1)


def port_teacher(x, pair, p, gap, u, v):
    direct, scale, center = p
    return direct * x + scale * pair * (u - center - gap) * (v - center + gap)


def build_instances():
    rows, specs, interventional = [], [], []
    for i, indices in enumerate(discovered_pairs()):
        rng = np.random.default_rng(77825 + i * 313)
        prior, x0, m0 = example(indices, rng, (4, 7, 5))
        initial = np.array(
            [rng.uniform(0.18, 0.27), rng.uniform(0.29, 0.52), rng.uniform(-0.16, 0.16)]
        )
        stage_one = teacher(x0, m0, initial, 0.0)
        fitted = np.linalg.lstsq(prior, stage_one, rcond=None)[0]
        checkpoint = np.array([fitted[0], fitted[3], -0.5 * fitted[2] / fitted[3], 0.0])
        np.testing.assert_allclose(
            prior @ coefficients(checkpoint[None], False)[0],
            stage_one,
            atol=1e-13,
            rtol=0.0,
        )
        train, x, pair = example(indices, rng, (5, 9, 6))
        held, hx, hp = example(indices, rng, (5, 15, 9))
        target = initial + rng.uniform(-0.025, 0.025, 3)
        migr = np.max(
            np.abs(
                held @ coefficients(checkpoint[None], False)[0]
                - held @ coefficients(checkpoint[None], True)[0]
            )
        )
        assert migr == 0.0
        spectrum = [
            physical_spectrum(train, checkpoint + [0.0, 0.0, 0.0, delta], False)[-1]
            for delta in (0.0, 1e-6, 1e-4, 1e-2)
        ]
        assert spectrum[0] == 0.0
        quotient_min = physical_spectrum(train, checkpoint, True)[-1]
        assert quotient_min > 0.0
        specs.append(
            {
                "atoms": [name(j) for j in indices],
                "prior_checkpoint": checkpoint.tolist(),
                "migration_error": float(migr),
                "factor_spectrum_min": spectrum,
                "squared_gap_min": quotient_min,
            }
        )
        noise = rng.uniform(-1.0, 1.0, size=len(x))
        for task, (gap, amplitude) in TASKS.items():
            values = teacher(x, pair, target, gap) + amplitude * noise
            exact = teacher(hx, hp, target, gap)
            row_id = len(rows)
            rows.append((checkpoint, train, values, held, exact, task, gap))
            if gap >= 0.0:
                signed_gap = gap**0.5 * (1 if i % 2 == 0 else -1)
                observed = port_design(x, pair, x, x)
                np.testing.assert_allclose(
                    observed[:, :4], train, atol=1e-14, rtol=1e-13
                )
                picked = np.argsort(-np.abs(pair), kind="stable")[:PORT_LABELS]
                delta = 0.75 * np.tile([1.0, -1.0], PORT_LABELS // 2)
                u, v = x[picked] + delta, x[picked] - delta
                observed[picked] = port_design(x[picked], pair[picked], u, v)
                port_values = values.copy()
                port_values[picked] = (
                    port_teacher(x[picked], pair[picked], target, signed_gap, u, v)
                    + amplitude * noise[picked]
                )
                u_test, v_test = hx - 0.27, hx + 0.17
                interventional.append(
                    {
                        "row": row_id,
                        "same_count": (
                            checkpoint,
                            observed,
                            port_values,
                            np.column_stack((held, np.zeros(len(held)))),
                            exact,
                        ),
                        "held_design": port_design(hx, hp, u_test, v_test),
                        "held_values": port_teacher(
                            hx, hp, target, signed_gap, u_test, v_test
                        ),
                        "signed_target": signed_gap,
                    }
                )
    return rows, specs, interventional


def train(rows, arm):
    initial, inputs, labels, held, values = (
        np.stack(field) for field in zip(*[row[:5] for row in rows], strict=True)
    )
    squared = arm == "squared_gap"
    ports = inputs.shape[-1] == 5
    p = initial.copy()
    if arm == "seeded_factor":
        p[:, 3] = SEED_GAP
    scale = np.mean(inputs[:, :, 1] ** 2, axis=1)
    normalizer = len(inputs[0]) * scale
    transpose = inputs.swapaxes(-1, -2)
    gram = (transpose @ inputs) / normalizer[:, None, None]
    rhs = (transpose @ labels[..., None]).squeeze(-1) / normalizer[:, None]
    m, v = np.zeros_like(p), np.zeros_like(p)
    trajectory, initial_drift = (
        [],
        np.max(
            np.abs(
                (
                    held
                    @ (
                        coefficients(p, squared, ports)
                        - coefficients(initial, False, ports)
                    )[..., None]
                )[..., 0]
            ),
            axis=1,
        ),
    )
    for t in range(STEPS + 1):
        c = coefficients(p, squared, ports)
        if t in (0, 1, 10, 50, 200, 700, STEPS):
            prediction = (held @ c[..., None]).squeeze(-1)
            trajectory.append(
                {
                    "step": t,
                    "mse": np.mean((prediction - values) ** 2, axis=1),
                    "gap_squared": p[:, 3].copy() if squared else p[:, 3] ** 2,
                }
            )
        if t == STEPS:
            break
        g = gradients(p, (gram @ c[..., None]).squeeze(-1) - rhs, squared)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        p -= (
            LR
            * (m / (1 - 0.9 ** (t + 1)))
            / (np.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-8)
        )
        if squared:
            p[:, 3] = np.maximum(p[:, 3], 0.0)
    if arm == "factor":
        assert np.count_nonzero(p[:, 3]) == 0
    return p, initial_drift, trajectory


def escape_audit():
    """Hold three coordinates fixed, checking the exact gap-only SGD recurrence."""
    target = 0.28**2
    eta = 0.2
    growth = 1 + 2 * eta * target
    threshold = 0.14
    trajectories = []
    for start in (0.0, 1e-8, 1e-5, 1e-3, 0.015):
        gap = start
        exit_step = None
        worst = 0.0
        for i in range(1801):
            if gap >= threshold:
                exit_step = i
                break
            p = np.array([[0.21, 1.0, 0.04, gap]])
            physical_gradient = np.array([[0.0, target - gap**2, 0.0, 0.0]])
            step = gap - eta * gradients(p, physical_gradient, False)[0, 3]
            formula = gap * (1 + 2 * eta * (target - gap**2))
            worst = max(worst, float(abs(step - formula)))
            gap = step
        assert worst < 1e-15
        trajectories.append(
            {
                "gap_initial": start,
                "escape_step": exit_step,
                "linearized_steps": None
                if start == 0
                else float(np.log(threshold / start) / np.log(growth)),
                "recurrence_max_error": worst,
            }
        )
    s, step = 0.0, 0
    while s < threshold**2:
        s += eta * (target - s)
        step += 1
    return {
        "small_gap_growth": growth,
        "threshold": threshold,
        "factor": trajectories,
        "squared_gap_steps": step,
    }


def evaluate():
    rows, graphs, ports = build_instances()
    outcomes = [{} for _ in rows]
    for arm in ARMS:
        final, drift, path = train(rows, arm)
        for i, entry in enumerate(outcomes):
            entry[arm] = {
                "parameters": final[i].tolist(),
                "migration_max_change": float(drift[i]),
                "trajectory": [
                    {
                        "step": p["step"],
                        "test_mse": float(p["mse"][i]),
                        "squared_gap": float(p["gap_squared"][i]),
                    }
                    for p in path
                ],
            }
    p, drift, path = train([trial["same_count"] for trial in ports], "port_factor")
    for i, trial in enumerate(ports):
        base = outcomes[trial["row"]]
        design, expected = trial["held_design"], trial["held_values"]
        signed_gap = trial["signed_target"]
        fitted = {}
        for sign_policy, params in (
            ("factor", np.array(base["factor"]["parameters"])),
            ("seeded_factor", np.array(base["seeded_factor"]["parameters"])),
            (
                "squared_gap_positive_branch",
                np.array(base["squared_gap"]["parameters"]),
            ),
            ("port_factor", p[i]),
        ):
            params = params.copy()
            if sign_policy == "squared_gap_positive_branch":
                params[3] = params[3] ** 0.5
            values = design @ coefficients(params[None], False, True)[0]
            fitted[sign_policy] = {
                "held_port_mse": float(np.mean((values - expected) ** 2)),
                "signed_gap": float(params[3]),
                "correct_branch_sign": bool(params[3] * signed_gap > 0.0),
            }
        base["port_learning"] = {
            "replaced_labels": PORT_LABELS,
            "total_labels": len(trial["same_count"][2]),
            "target_signed_gap": signed_gap,
            "migration_max_change": float(drift[i]),
            "shared_test_mse": float(path[-1]["mse"][i]),
            "held_port": fitted,
        }
    trials = []
    for i, (checkpoint, train_x, train_y, held, test_y, task, target_gap) in enumerate(
        rows
    ):
        polynomial = np.linalg.lstsq(train_x, train_y, rcond=None)[0]
        baseline = float(np.mean((held @ polynomial - test_y) ** 2))
        trials.append(
            {
                "graph": i // len(TASKS),
                "task": task,
                "target_squared_gap": target_gap,
                "polynomial_fit_mse": baseline,
                "arms": outcomes[i],
            }
        )
    return {
        "format": "visuaml-multiplicative-gate-learning-v1",
        "steps": STEPS,
        "graphs": graphs,
        "optimizer": "full-batch Adam, new moments at the task switch",
        "learning_rate": LR,
        "escape_audit": escape_audit(),
        "trials": trials,
    }


def summarize(receipt):
    results = {}
    for task in TASKS:
        cases = [c for c in receipt["trials"] if c["task"] == task]
        row = {"unconstrained_mse": median(c["polynomial_fit_mse"] for c in cases)}
        for arm in ARMS:
            outcomes = [c["arms"][arm] for c in cases]
            row[arm] = {
                "median_test_mse": median(
                    c["trajectory"][-1]["test_mse"] for c in outcomes
                ),
                "median_gap": median(
                    c["trajectory"][-1]["squared_gap"] ** 0.5 for c in outcomes
                ),
                "median_test_mse_200": median(
                    c["trajectory"][4]["test_mse"] for c in outcomes
                ),
                "maximum_edit_at_switch": max(
                    c["migration_max_change"] for c in outcomes
                ),
            }
        if task != "irreducible":
            tests = [c["arms"]["port_learning"] for c in cases]
            row["port_learning"] = {
                "median_shared_test_mse": median(c["shared_test_mse"] for c in tests),
                "maximum_edit_at_switch": max(c["migration_max_change"] for c in tests),
                "held_port": {
                    arm: {
                        "signs_matched": sum(
                            t["held_port"][arm]["correct_branch_sign"] for t in tests
                        ),
                        "median_mse": median(
                            t["held_port"][arm]["held_port_mse"] for t in tests
                        ),
                    }
                    for arm in tests[0]["held_port"]
                },
            }
        results[task] = row
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate()
    report["summary"] = summarize(report)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print("Reproduced gate training, migration, and the gap-only SGD recurrence.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
