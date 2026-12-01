"""Harvest higher-order input interactions and transfer typed motifs across layouts."""
from argparse import ArgumentParser
from itertools import combinations, product
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn

from interaction_contrast import AnchoredInterventions, witness_bound

OUT = Path(__file__).resolve().parents[1] / "evidence" / "interaction-motif-discovery.json"
PORTS = ("center", "control", "left", "right", "context")
RING = ((0,), (1,), (3,), (-2,), (-4,))
GRID = ((0, 0), (0, 1), (1, 0), (0, -2), (-2, 0))
FAMILIES = {
    "additive": ((0,), (1,), (4,)),
    "two-gates": ((0,), (1, 3), (2, 4)),
    "triple-only": ((0, 2, 4),),
    "overlap": ((1,), (3, 4), (0, 1, 4)),
    "four-only": ((0, 1, 2, 4),),
    "out-of-basis": ((1, 4),),
}
NOISE = .015
PROBE_COUNT = 10
SEEDS = (81021, 81022, 81023, 81024, 81025, 81026)
ALL = {size: tuple(combinations(range(len(PORTS)), size)) for size in range(1, 5)}
RIDGE = (0., 1e-5, 1e-3, .03, 1.)


def teacher(family, x):
    a, b, c, d, e = np.moveaxis(x, -1, 0)
    if family == "additive":
        return a + .7 * np.tanh(1.7 * b) + .55 * e**2
    if family == "two-gates":
        return a + 1.25 * np.tanh(1.7 * b) * d - .9 * c * e
    if family == "triple-only":
        return 1.8 * a * np.tanh(1.7 * c) * e
    if family == "overlap":
        return .6 * b + .7 * d * e + 1.45 * np.tanh(1.7 * a) * b * e
    if family == "four-only":
        return 2.1 * a * np.tanh(1.7 * b) * c * e
    if family == "out-of-basis":
        return np.sin(6 * b) * np.sin(5 * e)
    raise ValueError(f"unknown target: {family}")


def field_ports(field, offsets):
    axes = tuple(range(1, field.ndim))
    return np.stack([np.roll(field, offset, axis=axes) for offset in offsets], axis=-1)


def noisy_interventions(readout, rng):
    magnitudes = rng.uniform(.65, 1., size=(PROBE_COUNT, len(PORTS)))
    values = magnitudes * rng.choice((-1., 1.), size=magnitudes.shape)

    def measured(x):
        return readout(x) + rng.uniform(-NOISE, NOISE, size=len(x))

    return AnchoredInterventions(measured, values), values


def probe_levels(experiment, values, levels):
    found, diagnostics = [], []
    for order in levels:
        cap = witness_bound(order, NOISE)
        for edge, observed in zip(ALL[order], experiment.contrasts(ALL[order]), strict=True):
            best = int(np.argmax(np.abs(observed)))
            strongest = float(abs(observed[best]))
            active = strongest > cap
            if active:
                found.append(edge)
            diagnostics.append({"ports": list(edge), "max_abs": strongest, "contrast": float(observed[best]),
                                "levels": values[best, list(edge)].tolist(), "bound": cap, "witness": active})
    return tuple(found), diagnostics


def features(x, edges):
    basis = np.stack((x, np.tanh(1.7 * x), x**2), axis=-1)
    columns = [np.ones(x.shape[:-1])]
    for edge in edges:
        for selection in product(range(3), repeat=len(edge)):
            columns.append(np.prod([basis[..., p, b] for p, b in zip(edge, selection, strict=True)], axis=0))
    return np.stack(columns, axis=-1)


def fit_and_score(edges, training, validation, test_ring, test_grid):
    design = features(training[0], edges)
    left, spectrum, right = np.linalg.svd(design, full_matrices=False)
    projected = left.T @ training[1]
    inverse = np.divide(1., spectrum, out=np.zeros_like(spectrum), where=spectrum > 1e-7 * spectrum[0])
    factors = [inverse, *(spectrum / (spectrum**2 + value) for value in RIDGE[1:])]
    coefficients = right.T @ (np.stack(factors, axis=1) * projected[:, None])
    validation_predictions = features(validation[0], edges) @ coefficients
    validation_errors = np.mean(np.square(validation_predictions - validation[1][:, None]), axis=0)
    selected = int(np.argmin(validation_errors))
    coef = coefficients[:, selected]
    def score(data):
        x, y = data
        return float(np.mean(np.square(features(x, edges) @ coef - y)))
    return {"parameters": len(coef), "ridge": RIDGE[selected], "validation_mse": float(validation_errors[selected]),
            "ring_mse": score(test_ring), "grid_mse": score(test_grid)}


def shuffled_edges(edges, rng):
    result = []
    for order, options in ALL.items():
        count = sum(len(edge) == order for edge in edges)
        # Same number and arity of edges. Preserve discovered singleton evidence.
        if order == 1:
            result.extend(edge for edge in edges if len(edge) == 1)
        else:
            other = [edge for edge in options if edge not in edges]
            sample = rng.choice(len(other), count, replace=False)
            result.extend(other[i] for i in sample)
    return tuple(result)


def audit_analytic(family, seed):
    rng = np.random.default_rng(seed)
    readout = lambda x: teacher(family, x)
    experiment, values = noisy_interventions(readout, rng)
    found, witnesses = probe_levels(experiment, values, (1, 2, 3))
    x_train = rng.uniform(-1, 1, size=(144, len(PORTS)))
    x_valid = rng.uniform(-1, 1, size=(192, len(PORTS)))
    ring = field_ports(rng.uniform(-1, 1, size=(72, 29)), RING)
    grid = field_ports(rng.uniform(-1, 1, size=(48, 9, 11)), GRID)
    train, val, ring_test, grid_test = [(x, readout(x)) for x in (x_train, x_valid, ring, grid)]
    initial = fit_and_score(found, train, val, ring_test, grid_test)
    expanded = initial["validation_mse"] > .005
    if expanded:
        extra, results = probe_levels(experiment, values, (4,))
        found += extra
        witnesses += results
    support = tuple((p,) for p in sorted({i for edge in found for i in edge}))
    alternate = shuffled_edges(found, rng)
    scopes = {"witnessed": found, "scope_only": support, "shuffled": alternate,
              "dense_up_to_three": (*ALL[1], *ALL[2], *ALL[3])}
    fits = {name: fit_and_score(edges, train, val, ring_test, grid_test) for name, edges in scopes.items()}
    assert fits["witnessed"]["parameters"] == fits["shuffled"]["parameters"]
    assert not (set(found) - set(FAMILIES[family]))
    return {"family": family, "seed": seed, "edges": [list(edge) for edge in found], "witnesses": witnesses,
            "expanded": expanded, "observed_rows": experiment.observed_rows, "initial": initial, "fits": fits}


def audit_trained(family, seed):
    rng = np.random.default_rng(seed + 10000)
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(5, 40), nn.SiLU(), nn.Linear(40, 40), nn.SiLU(), nn.Linear(40, 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=.004)
    for _ in range(720):
        x = rng.uniform(-1, 1, size=(192, len(PORTS))).astype(np.float32)
        y = teacher(family, x)
        loss = (network(torch.from_numpy(x)).squeeze(-1) - torch.from_numpy(y)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    network.eval()

    @torch.no_grad()
    def response(x):
        return network(torch.from_numpy(x.astype(np.float32))).squeeze(-1).numpy().astype(np.float64)

    x = rng.uniform(-1, 1, size=(1024, len(PORTS)))
    test_mse = float(np.mean(np.square(response(x) - teacher(family, x))))
    experiment, values = noisy_interventions(response, rng)
    found, witnessed = probe_levels(experiment, values, (1, 2, 3, 4))
    draws = (rng.uniform(-1, 1, size=(144, len(PORTS))), rng.uniform(-1, 1, size=(192, len(PORTS))),
             field_ports(rng.uniform(-1, 1, size=(72, 29)), RING),
             field_ports(rng.uniform(-1, 1, size=(48, 9, 11)), GRID))
    distillation_data = [(ports, response(ports.reshape(-1, len(PORTS))).reshape(ports.shape[:-1]))
                         for ports in draws]
    scope_only = tuple((i,) for i in sorted({p for edge in found for p in edge}))
    distillation = {name: fit_and_score(edges, *distillation_data)
                    for name, edges in (("witnessed", found), ("scope_only", scope_only))}
    exact = set(FAMILIES[family])
    return {"family": family, "seed": seed, "network_test_mse": test_mse,
            "edges": [list(edge) for edge in found], "witnesses": witnessed, "observed_rows": experiment.observed_rows,
            "teacher_edges_found": len(exact.intersection(found)), "teacher_edges": len(exact),
            "additional_network_edges": len(set(found) - exact), "distillation": distillation}


def audit_context():
    """A pair can be silent at the anchor but active when a third port is present."""
    query = np.array([[.5, -.75, .5]])
    experiment = AnchoredInterventions(lambda x: x.prod(axis=1), query)
    held_zero, = experiment.contrasts(((0, 1),))
    assert experiment.observed_rows == 4
    triple, = experiment.contrasts(((0, 1, 2),))
    assert experiment.observed_rows == 8
    fixed = AnchoredInterventions(lambda x: x[:, 0] * x[:, 1], query)
    held_one, = fixed.contrasts(((0, 1),))
    assert held_zero[0] == 0 and held_one[0] == -.375 and triple[0] == -.1875
    return {"pair_with_third_zero": float(held_zero[0]), "pair_with_third_one": float(held_one[0]),
            "anchored_three_way": float(triple[0])}


def evaluate():
    analytic = [audit_analytic(family, seed) for family in FAMILIES for seed in SEEDS]
    learned = [audit_trained(family, seed) for family in FAMILIES for seed in SEEDS[:3]]
    report = {}
    for family, edges in FAMILIES.items():
        cases = [row for row in analytic if row["family"] == family]
        trained = [row for row in learned if row["family"] == family]
        report[family] = {
            "exact_scope": sum(tuple(map(tuple, row["edges"])) == edges for row in cases),
            "number_expanding_order": sum(row["expanded"] for row in cases),
            "median_grid": {arm: float(np.median([row["fits"][arm]["grid_mse"] for row in cases]))
                            for arm in cases[0]["fits"]},
            "trained_teacher_edges_found": sum(row["teacher_edges_found"] for row in trained),
            "trained_teacher_edges": sum(row["teacher_edges"] for row in trained),
            "trained_additional_network_edges": sum(row["additional_network_edges"] for row in trained),
            "trained_network_median_test_mse": float(np.median([row["network_test_mse"] for row in trained])),
            "distilled_grid_mse_vs_network": {arm: float(np.median([
                row["distillation"][arm]["grid_mse"] for row in trained]))
                for arm in ("witnessed", "scope_only")},
        }
    return {"format": "visuaml-interaction-motifs-v1", "ports": list(PORTS), "summary": report,
            "analytic": analytic, "learned": learned, "context_fixture": audit_context(),
            "noise_cap": NOISE, "probes_per_edge": PROBE_COUNT,
            "environment": {"numpy": np.__version__, "torch": str(torch.__version__),
                            "python": platform.python_version(), "threads": torch.get_num_threads()}}


def main():
    parser = ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate()
    if args.write:
        header = json.dumps({key: value for key, value in report.items() if key not in ("analytic", "learned")}, indent=2)
        sections = []
        for key in ("analytic", "learned"):
            body = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in report[key])
            sections.append(f'  "{key}": [\n' + body + "\n  ]")
        OUT.write_text(header[:-2] + ",\n" + ",\n".join(sections) + "\n}\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced every interaction witness, fit, and transfer comparison.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
