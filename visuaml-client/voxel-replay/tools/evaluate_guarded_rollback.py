"""Leave one output exactly unchanged at write time and plan across several possible interludes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

import evaluate_rollback_motifs as baseline


SCENARIOS = 4
FRESH_TRIALS = 24
DOSE = .80


def trial(net, data):
    history, interludes, followups, held_interludes, held_followups = data
    initial = net.advance(net.empty(1).squeeze(0), history)
    reader, guard = net.read.weight[:, :baseline.PORT]
    null_basis = torch.linalg.qr(guard[:, None], mode="complete").Q[:, 1:]
    reduced_reader = reader @ null_basis
    if reduced_reader.norm() < 1e-9:
        raise RuntimeError("The guarded target is infeasible on the write port.")
    target = DOSE * reader.norm()
    dose = float(target / reduced_reader.norm())

    def jacobian(suffix, future):
        measure = baseline.response(net, initial, suffix, future)
        return torch.autograd.functional.jacobian(
            lambda delta: measure(null_basis @ delta)[1], initial.new_zeros(baseline.PORT-1), vectorize=True,
        )

    start = perf_counter()
    aligned = dose * reduced_reader / reduced_reader.norm()
    aligned_seconds = perf_counter() - start
    start = perf_counter()
    first = jacobian(interludes[0], followups[0])
    single = baseline.propose(reduced_reader, first, dose)
    single_seconds = perf_counter() - start
    start = perf_counter()
    rest = [jacobian(a, b) for a, b in zip(interludes[1:], followups[1:], strict=True)]
    robust = baseline.propose(reduced_reader, torch.cat([first, *rest]) / SCENARIOS**.5, dose)
    # Charge the full cost to the robust route even though it reuses the first probe here.
    robust_seconds = single_seconds + perf_counter() - start
    probes = [baseline.response(net, initial, a, b) for a, b in
              zip(held_interludes, held_followups, strict=True)]
    design = baseline.response(net, initial, interludes[0], followups[0])
    results = {}
    for name, coeff, elapsed in (("aligned", aligned, aligned_seconds), ("single", single, single_seconds),
                                ("robust", robust, robust_seconds)):
        delta = null_basis @ coeff
        change = net.output(baseline.write(initial, delta)) - net.output(initial)
        if abs(float(change[0] - target)) > 1e-11 or abs(float(change[1])) > 1e-11:
            raise RuntimeError("An edit missed its target or changed the immediate guard.")
        if float(delta.norm()) > 1.5*dose + 1e-11:
            raise RuntimeError("An edit exceeded the shared norm cap.")
        results[name] = {"planned_output_l2": float(design(delta)[1].norm()),
                         "unseen_output_l2": [float(probe(delta)[1].norm()) for probe in probes],
                         "gain": float(change[0]), "guard": float(change[1]), "write_norm": float(delta.norm()),
                         "proposal_seconds": elapsed}
    return {"guarded_min_norm": dose, "arms": results}


def run():
    torch.set_num_threads(2)
    models = []
    for kind in baseline.KINDS:
        for seed in baseline.SEEDS:
            net, fit_error = baseline.fit(kind, seed)
            rng = torch.Generator().manual_seed(55_012 + seed)
            history = baseline.stream(rng, FRESH_TRIALS, baseline.HISTORY, dtype=torch.float64)

            def scenarios(count, length, scale):
                batch = baseline.stream(rng, FRESH_TRIALS * count, length, scale, torch.float64)
                return batch.reshape(FRESH_TRIALS, count, length, baseline.INPUTS)

            streams = (history, scenarios(SCENARIOS, baseline.INTERLUDE, 1.),
                       scenarios(SCENARIOS, baseline.FUTURE, 1.), scenarios(3, baseline.INTERLUDE, 1.5),
                       scenarios(3, baseline.FUTURE, 1.5))
            traces = [trial(net, data) for data in zip(*streams, strict=True)]
            models.append({"architecture": kind, "seed": seed, "validation_relative_rmse": fit_error,
                           "trials": traces})
            print(kind, seed, len(traces), flush=True)
    return {"torch": torch.__version__, "planning_scenarios": SCENARIOS, "dose": DOSE,
            "models": models, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "baseline_sha256": sha256(Path(baseline.__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
