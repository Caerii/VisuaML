"""Compare local protection with finite score correction during GPT-2 query fitting."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_learning import loss, margins
from evaluate_local_gpt2_query_protection import (
    TOP,
    clean_distribution,
    fisher_features,
    preservation,
    protected_sample,
)
from evaluate_local_gpt2_query_sequence import (
    AUDIT_PROMPTS,
    GUARD_PROMPTS,
    ORDERS,
    OUT as BASELINE,
    RADIUS,
    STEPS,
    protected_basis,
    step_task,
    task_data,
    task_score,
    task_slopes,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-gpt2-query-correction.json"
)
CHUNKS = 4
POLICIES = ("refresh-within-task", "correct-within-task")


def response(probe, samples, query):
    return torch.cat([margins(probe, sample, query) for sample in samples])


def slopes(probe, samples, query):
    return torch.cat([task_slopes(probe, sample, query) for sample in samples])


def remove_projection(vector, basis):
    return vector - (vector @ basis) @ basis.T


def clip(step):
    return step * (RADIUS / step.norm().clamp_min(RADIUS))


def refresh(probe, prior, query, generic):
    matrix = remove_projection(slopes(probe, prior, query), generic)
    left, sigma, right = torch.linalg.svd(matrix, full_matrices=False)
    keep = sigma > sigma[0] * 1e-7
    return left[:, keep], sigma[keep], right[keep]


def correct(probe, prior, start, step, generic, desired):
    state = start + step.reshape_as(start)
    left, sigma, right = refresh(probe, prior, state, generic)
    with torch.no_grad():
        error = response(probe, prior, state) - desired
        best_step, best_error = step, error.norm()
        # A damped least-squares correction changes the old scores in reverse.
        damp = sigma[0] * 1e-3
        weight = sigma / (sigma.square() + damp.square())
        direction = -(right.T @ (weight * (left.T @ error)))
        direction = remove_projection(direction, generic)
        for fraction in (1.0, 0.5, 0.25):
            candidate = clip(step + fraction * direction)
            candidate_error = (
                response(probe, prior, start + candidate.reshape_as(start)) - desired
            ).norm()
            if candidate_error < best_error:
                best_step, best_error = candidate, candidate_error
        audit = {
            "before_rms": float(error.norm() / error.numel() ** 0.5),
            "after_rms": float(best_error / error.numel() ** 0.5),
        }
    return best_step, audit


def train_task(probe, sample, prior, start, generic, repairs):
    if not prior:
        return step_task(probe, sample, start, generic), []
    with torch.no_grad():
        desired = response(probe, prior, start)
    step = torch.zeros(start.numel(), dtype=torch.float64)
    assert STEPS % CHUNKS == 0
    diagnostics = []
    for _ in range(CHUNKS):
        _, _, right = refresh(probe, prior, start + step.reshape_as(start), generic)
        for _ in range(STEPS // CHUNKS):
            step.requires_grad_()
            scores = margins(probe, sample, start + step.reshape_as(start))
            gradient = torch.autograd.grad(loss(scores, sample.labels), step)[0]
            with torch.no_grad():
                gradient = remove_projection(
                    remove_projection(gradient, generic), right.T
                )
                step = clip(
                    step - RADIUS * 0.15 * gradient / gradient.norm().clamp_min(1e-8)
                )
        if repairs:
            step, trace = correct(probe, prior, start, step, generic, desired)
            diagnostics.append(trace)
    assert (generic.T @ step).abs().max() < 1e-8
    return step.reshape_as(start), diagnostics


def evaluate():
    probe = Probe("gpt2")
    probe.model.requires_grad_(False)
    previous = json.loads(BASELINE.read_bytes())
    assert previous["revision"] == probe.revision
    assert previous["step_radius"] == RADIUS and previous["optimizer_steps"] == STEPS
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in ORDERS[0]}
    test = {t: task_data(probe, t, "test", anchors) for t in ORDERS[0]}
    calibration = protected_sample(probe, GUARD_PROMPTS, anchors)
    audit = protected_sample(probe, AUDIT_PROMPTS, anchors)
    clean = clean_distribution(probe, audit, vocab)
    top = clean_distribution(probe, calibration, vocab).topk(TOP, dim=-1)
    guard = fisher_features(
        probe, calibration, vocab[top.indices], top.values.log_softmax(-1)
    )
    generic = protected_basis([guard])
    sample = train["names"]
    zero = torch.zeros(
        sample.keys.shape[1:2] + sample.keys.shape[-1:], dtype=torch.float64
    )
    runs = {}
    for order in ORDERS:
        key = "/".join(order)
        policies = {}
        for arm in POLICIES:
            point = zero.clone()
            stages = []
            for i, current in enumerate(order):
                prior_tasks = order[:i]
                prior = [train[task] for task in prior_tasks]
                update, corrections = train_task(
                    probe,
                    train[current],
                    prior,
                    point,
                    generic,
                    arm == "correct-within-task",
                )
                with torch.no_grad():
                    drift = {}
                    for task in prior_tasks:
                        moved = margins(probe, train[task], point + update) - margins(
                            probe, train[task], point
                        )
                        drift[task] = float(moved.square().mean().sqrt())
                point = point + update
                stage = {
                    "trained": current,
                    "update_norm": float(update.norm()),
                    "old_training_margin_movement_rms": drift,
                    "repairs": corrections,
                    "held_out_tasks": {
                        t: task_score(probe, task, point) for t, task in test.items()
                    },
                    "unrelated": preservation(probe, audit, point, vocab, clean),
                }
                if i == 0:
                    old = previous["orders"][key]["refreshed"][0]
                    assert stage["held_out_tasks"] == old["held_out_tasks"]
                    assert stage["unrelated"] == old["unrelated"]
                stages.append(stage)
            policies[arm] = stages
        runs[key] = policies
        print("Completed", key, flush=True)
    return {
        "format": "visuaml-local-gpt2-query-correction-v1",
        "revision": probe.revision,
        "chunks": CHUNKS,
        "optimizer_steps": STEPS,
        "step_radius": RADIUS,
        "rows": previous["rows"],
        "orders": runs,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the sequential margin correction experiment.")
    for order, arms in result["orders"].items():
        for arm, stages in arms.items():
            print(
                order,
                arm,
                stages[-1]["old_training_margin_movement_rms"],
                {t: s["loss"] for t, s in stages[-1]["held_out_tasks"].items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
