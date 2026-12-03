"""Test whether moving ReLU gates into the data restores learned switching."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

import evaluate_recurrent_line_regions as first
from visuaml.compiler_lab.recurrent_line import RecurrentReLU, restrict_schedule


ARMS = ("default", "centered", "recentered", "known_gate")
SEEDS = (17, 89, 131)
UPDATES = 550
INTERVENTION = 100
BOUNDARY_TOLERANCE = Q(1, 64)


def samples(rng, n):
    points = torch.rand(n, 3, generator=rng)
    points[:, 2] = (points[:, 2]-.5)/2
    return points


def center_gates(model):
    with torch.no_grad():
        midpoint = model.gate.weight.new_tensor([.5, .5, 0.])
        model.gate.bias.copy_(-(model.gate.weight @ midpoint))


def freeze_teacher_gate(model):
    with torch.no_grad():
        model.gate.weight.zero_()
        model.gate.bias.fill_(-1.)
        model.gate.weight[0].copy_(model.gate.weight.new_tensor([1., .16, -.22]))
        model.gate.bias[0] = -.53
    model.gate.requires_grad_(False)


def train(family, width, seed, arm):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1603)
    model = first.TorchCell(width)
    diagnostics = samples(torch.Generator().manual_seed(seed+4203), 2048)
    expected = first.teacher(diagnostics, family)
    if arm == "centered":
        center_gates(model)
    if arm == "known_gate":
        freeze_teacher_gate(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.015)

    def inspect(step):
        with torch.no_grad():
            gates = model.gate(diagnostics)
            return {"step": step, "validation_rmse": float((model(diagnostics)-expected).square().mean().sqrt()),
                    "active_share": (gates > 0).float().mean(0).tolist(),
                    "gate_min": gates.min(0).values.tolist(), "gate_max": gates.max(0).values.tolist()}

    started = perf_counter()
    history = [inspect(0)]
    for step in range(1, UPDATES+1):
        batch = samples(rng, 96)
        optimizer.zero_grad()
        (model(batch)-first.teacher(batch, family)).square().mean().backward()
        optimizer.step()
        if step in (25, INTERVENTION, 250, UPDATES):
            history.append(inspect(step))
        if step == INTERVENTION and arm == "recentered":
            # Retain the optimizer state and other parameters across the intervention.
            center_gates(model)
            history.append(dict(inspect(step), intervention="recenter"))
    return model.eval().double().requires_grad_(False), history, perf_counter()-started


def teacher_cell(family):
    first_row = ("1.63", "-.12", ".1", ".035") if family == "folding" else (".53", "-.08", ".13", ".18")
    second_row = (".2", ".44", "0", ".08")
    mix = ("-3.04",) if family == "folding" else ("-.45",)
    return RecurrentReLU((first_row, second_row), (("1", ".16", "-.22", "-.53"),), (mix, (".10",)))


def compare_boundaries(learned, teacher):
    inferred = [r.lower for r in learned.regions[1:]]
    reference = [r.lower for r in teacher.regions[1:]]
    a = b = matched = 0
    while a < len(inferred) and b < len(reference):
        distance = inferred[a] - reference[b]
        if distance < -BOUNDARY_TOLERANCE:
            a += 1
        elif distance > BOUNDARY_TOLERANCE:
            b += 1
        else:
            a += 1
            b += 1
            matched += 1
    return {"learned": len(inferred), "teacher": len(reference), "matched": matched}


def audit(model, family):
    cell = model.exact()
    teacher_exact = teacher_cell(family)
    runs = []
    for line_name, initial in first.LINES.items():
        for schedule_name, schedule in first.SCHEDULES.items():
            compiled = restrict_schedule(cell, initial, schedule)
            teacher_map = restrict_schedule(teacher_exact, initial, schedule)
            checked = first.check_restriction(cell, initial, schedule, compiled)
            probes = [Q(i, 127) for i in range(128)]
            state = torch.tensor([[float(a(t)) for a in initial] for t in probes], dtype=torch.float64)
            reference = state
            for u in schedule:
                control = state.new_full((len(probes), 1), float(u))
                state = model(torch.cat((state, control), 1))
                reference = first.teacher(torch.cat((reference, control), 1), family)
            compiled_float = state.new_tensor([[float(x) for x in compiled(t)] for t in probes])
            max_error = float((state-compiled_float).abs().max())
            if max_error > 1e-10:
                raise RuntimeError("Native recurrent execution disagrees with the compiled readout.")
            exact_teacher = state.new_tensor([[float(x) for x in teacher_map(t)] for t in probes])
            if float((exact_teacher-reference).abs().max()) > 1e-10:
                raise RuntimeError("Reference compiler and Torch teacher disagree.")
            runs.append({"line": line_name, "schedule": schedule_name, "exact_checks": checked,
                         "regions": [count.output_regions for count in compiled.counts],
                         "boundaries": compare_boundaries(compiled, teacher_map),
                         "teacher_rmse": float((state-reference).square().mean().sqrt()),
                         "native_max_error": max_error})
    return runs


def run():
    torch.set_num_threads(2)
    models = []
    for family in ("folding", "contracting"):
        for width in first.WIDTHS:
            for seed in SEEDS:
                for arm in ARMS:
                    cell, history, seconds = train(family, width, seed, arm)
                    outcomes = audit(cell, family)
                    models.append({"family": family, "width": width, "seed": seed, "arm": arm, "history": history,
                                   "seconds": seconds, "runs": outcomes})
                    print(family, width, seed, arm, round(history[-1]["validation_rmse"], 5), flush=True)
    return {"format": "visuaml-recurrent-gate-learning-v1", "torch": torch.__version__, "models": models,
            "boundary_tolerance": str(BOUNDARY_TOLERANCE),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "baseline_sha256": sha256(Path(first.__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
