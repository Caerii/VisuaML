"""Audit recurrent line restrictions on designed and learned circuits."""

from argparse import ArgumentParser
from dataclasses import asdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn

from visuaml.compiler_lab.recurrent_line import Affine, RecurrentReLU, RegionLimitExceeded, restrict_schedule
from visuaml.compiler_lab import recurrent_line


SEEDS = (17, 89)
WIDTHS = (2, 4)
HORIZON = 8
SCHEDULES = {
    "steady": (Q(0),)*HORIZON,
    "alternating": (Q(1, 8), Q(-1, 8))*4,
    "shifted": tuple(Q(x, 32) for x in (8, 10, 7, -9, -10, -8, 8, 10)),
}
LINES = {
    "forward": (Affine(1, 0), Affine(Q(1, 5), Q(1, 16))),
    "reverse": (Affine(-1, 1), Affine(Q(-1, 10), Q(5, 16))),
}


def replay(cell, initial, controls, parameter):
    state = tuple(line(parameter) for line in initial)
    for control in controls:
        state = cell.step(state, control)
    return state


def check_restriction(cell, initial, controls, restriction):
    points = {Q(n, 33) for n in range(34)}
    for region in restriction.regions:
        points.update((region.lower, (region.lower+region.upper)/2, region.upper))
    for t in points:
        if restriction(t) != replay(cell, initial, controls, t):
            raise RuntimeError(f"Compiled rational state disagreed with direct replay at {t}.")
    for a, b in zip(restriction.regions, restriction.regions[1:]):
        if a.upper != b.lower or a.value(a.upper) != b.value(b.lower):
            raise RuntimeError("Adjacent state regions must meet continuously.")
    return len(points)


def duration(fn):
    start = perf_counter()
    result = fn()
    return result, perf_counter()-start


def count_controls():
    cases = {
        "fold": RecurrentReLU(((2, 0, 0),), ((1, 0, Q(-1, 2)),), ((-4,),)),
        "contracting": RecurrentReLU(((Q(1, 4), 0, Q(1, 4)),), ((1, 0, Q(-1, 2)),), ((Q(1, 4),),)),
        "cancelled_gate": RecurrentReLU(((1, 0, 0),), ((1, 1, Q(-1, 2)),), ((0,),)),
    }
    initial = (Affine(1, 0),)
    rows = {}
    for name, cell in cases.items():
        controls = (Q(0),)*12
        restriction = restrict_schedule(cell, initial, controls)
        # Verify every midpoint and endpoint through depth eight. At depth 12
        # check independent interior points without expanding verification work.
        sub = restrict_schedule(cell, initial, controls[:8])
        checks = check_restriction(cell, initial, controls[:8], sub)
        for i in range(127):
            point = Q(7*i, 887)
            if restriction(point) != replay(cell, initial, controls, point):
                raise RuntimeError("Long constructed rollout failed replay.")
        rows[name] = {"counts": [asdict(x) for x in restriction.counts], "checks": checks+127}
    fold_counts = rows["fold"]["counts"]
    if [c["output_regions"] for c in fold_counts] != [2**d for d in range(1, 13)]:
        raise RuntimeError("The known folding control must double its region count each step.")
    try:
        restrict_schedule(cases["fold"], initial, (0,)*12, max_regions=63)
    except RegionLimitExceeded as exc:
        if exc.step != 6:
            raise RuntimeError("Region limit triggered at the wrong depth.") from exc
        rows["budget_stop"] = {"step": exc.step, "limit": exc.limit}
    else:
        raise RuntimeError("Expected a region limit failure on the folding control.")
    return rows


class TorchCell(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.skip = nn.Linear(3, 2)
        self.gate = nn.Linear(3, width)
        self.mix = nn.Linear(width, 2, bias=False)

    def forward(self, inputs):
        return self.skip(inputs) + self.mix(torch.relu(self.gate(inputs)))

    def exact(self):
        def rows(layer):
            return torch.cat((layer.weight, layer.bias[:, None]), 1).detach().tolist()

        return RecurrentReLU(rows(self.skip), rows(self.gate), self.mix.weight.detach().tolist())


def teacher(inputs, family):
    x, y, u = inputs.unbind(-1)
    gate = torch.relu(x+.16*y-.22*u-.53)
    if family == "folding":
        return torch.stack((.035+1.63*x-.12*y+.1*u-3.04*gate, .08+.44*y+.2*x+.10*gate), -1)
    return torch.stack((.18+.53*x-.08*y+.13*u-.45*gate, .08+.44*y+.2*x+.10*gate), -1)


def train(family, width, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1603)
    cell = TorchCell(width)
    optimizer = torch.optim.Adam(cell.parameters(), lr=.015)

    def inputs(n):
        sample = torch.rand(n, 3, generator=rng)
        sample[:, 2] = (sample[:, 2]-.5)/2
        return sample

    for _ in range(550):
        batch = inputs(96)
        optimizer.zero_grad()
        (cell(batch)-teacher(batch, family)).square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        batch = inputs(2048)
        error = float((cell(batch)-teacher(batch, family)).square().mean().sqrt())
    return cell.eval().double().requires_grad_(False), error


def audit_learned(family, width, seed):
    model, one_step = train(family, width, seed)
    cell = model.exact()
    probes = [Q(i, 255) for i in range(256)]
    results = []
    for line_name, initial in LINES.items():
        for schedule_name, schedule in SCHEDULES.items():
            compiled, build_seconds = duration(lambda: restrict_schedule(cell, initial, schedule))
            count = check_restriction(cell, initial, schedule, compiled)
            direct_seconds, indexed_seconds = [], []
            for order in ("direct", "indexed", "indexed", "direct"):
                if order == "direct":
                    raw, elapsed = duration(lambda: [replay(cell, initial, schedule, t) for t in probes])
                    direct_seconds.append(elapsed)
                else:
                    indexed, elapsed = duration(lambda: [compiled(t) for t in probes])
                    indexed_seconds.append(elapsed)
            if raw != indexed:
                raise RuntimeError("The timed queries did not reproduce direct exact arithmetic.")

            start = torch.tensor([[float(f(t)) for f in initial] for t in probes], dtype=torch.float64)
            native, expected = start, start
            for u in schedule:
                control = start.new_full((len(probes), 1), float(u))
                native = model(torch.cat((native, control), dim=1))
                expected = teacher(torch.cat((expected, control), dim=1), family)
            exact_states = start.new_tensor([[float(x) for x in row] for row in indexed])
            native_max = float((native-exact_states).abs().max())
            if native_max > 1e-10:
                raise RuntimeError("Torch execution drifted from the rational weights beyond the audit tolerance.")
            tangent = compiled.regions[0]
            linear = start.new_tensor([[float(x) for x in tangent.value(t)] for t in probes])
            results.append({"line": line_name, "schedule": schedule_name, "checks": count,
                            "counts": [asdict(x) for x in compiled.counts], "native_max_error": native_max,
                            "teacher_rollout_rmse": float((native-expected).square().mean().sqrt()),
                            "single_region_rmse": float((linear-native).square().mean().sqrt()),
                            "build_seconds": build_seconds, "direct_seconds": median(direct_seconds),
                            "indexed_seconds": median(indexed_seconds), "queries": len(probes)})
    return {"family": family, "width": width, "seed": seed, "one_step_rmse": one_step, "runs": results,
            "weights": {name: [[str(x) for x in row] for row in getattr(cell, name)]
                        for name in ("skip", "gates", "mix")}}


def run():
    torch.set_num_threads(2)
    controls = count_controls()
    learned = []
    for family in ("folding", "contracting"):
        for width in WIDTHS:
            for seed in SEEDS:
                row = audit_learned(family, width, seed)
                learned.append(row)
                print(family, width, seed, round(row["one_step_rmse"], 5), flush=True)
    return {"format": "visuaml-recurrent-line-regions-v1", "torch": torch.__version__, "controls": controls,
            "learned": learned, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "compiler_sha256": sha256(Path(recurrent_line.__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
