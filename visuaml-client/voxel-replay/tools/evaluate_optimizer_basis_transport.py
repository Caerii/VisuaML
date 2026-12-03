"""Replay mid-training basis rewrites on pretrained expert and attention motifs."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import torch

import evaluate_trained_motif_transfer as trained
from evaluate_learning_motif_transport import attention_outputs, change_of_basis
from optimizer_basis_transport import ChannelBasis, MonomialAdam, MonomialAdamW, SourceBasisOptimizer

OUT = trained.OUT.parent / "optimizer-basis-transport.json"
WARMUP = 7
CONTINUATION = 16
EPS = 1e-3


def parameters(values):
    return tuple(torch.nn.Parameter(value.detach().clone()) for value in values)


def optimizer_for(algorithm, values):
    if algorithm == "momentum":
        return torch.optim.SGD(values, lr=.025, momentum=.81, nesterov=True)
    if algorithm == "adamw":
        return torch.optim.AdamW(values, lr=.018, betas=(.81, .94), eps=EPS,
                                 weight_decay=.1, foreach=False)
    return torch.optim.Adam(values, lr=.018, betas=(.81, .94), eps=EPS, foreach=False)


def forward(values, inputs):
    if len(values) == 2:
        encoder, readout = values
        return inputs @ encoder.T @ readout.T
    return attention_outputs(values, inputs)


def advance(adapter, values, inputs, wanted):
    for weight in values:
        weight.grad = None
    (forward(values, inputs)-wanted).square().mean().backward()
    adapter.step()


def monomial(width, rng):
    permutation = torch.from_numpy(rng.permutation(width))
    scale = torch.linspace(.45, 2.7, width, dtype=torch.float64)
    scale[::2] *= -1
    return torch.eye(width, dtype=torch.float64)[permutation]*scale[:, None]


def run_case(initial, rng, algorithm, kind):
    width = initial[0].shape[-1]
    dimensions = (5, 5, width) if len(initial) > 2 else (12, width)
    held_shape = (4, 9, width) if len(initial) > 2 else (19, width)
    tasks = [tuple(w+torch.from_numpy(rng.normal(size=w.shape))*(.16/width**.5) for w in initial)
             for _ in range(2)]
    batches = [torch.from_numpy(rng.normal(size=dimensions)) for _ in range(WARMUP+CONTINUATION)]
    targets = [forward(tasks[i >= WARMUP], batch) for i, batch in enumerate(batches)]
    held = torch.from_numpy(rng.normal(size=held_shape))
    held_target = forward(tasks[1], held)

    native = parameters(initial)
    original = optimizer_for(algorithm, native)
    for i in range(WARMUP):
        advance(original, native, batches[i], targets[i])
    warm_values = tuple(weight.detach().clone() for weight in native)
    checkpoint = deepcopy(original.state_dict())
    gauge = monomial(width, rng) if kind == "monomial" else change_of_basis(width, "anisotropic", rng)
    basis = ChannelBasis.from_matrix(gauge)
    moved = (*warm_values[:-2], *basis.factors(*warm_values[-2:]))
    assert torch.allclose(forward(warm_values, held), forward(moved, held), atol=1e-12, rtol=1e-12)
    second_basis = ChannelBasis.from_matrix(change_of_basis(width, "anisotropic", rng))
    arms = ("native", "ordinary_copied_state", "ordinary_reset", "source_state", "source_state_two_rewrites")
    if algorithm in ("adam", "adamw") and kind == "monomial":
        arms += ("migrated_diagonal",)
    traces = {}
    for arm in arms:
        run = parameters(warm_values if arm == "native" else moved)
        if arm in ("source_state", "source_state_two_rewrites", "migrated_diagonal"):
            source = parameters(warm_values)
            optimizer = optimizer_for(algorithm, source)
            optimizer.load_state_dict(deepcopy(checkpoint))
            if arm.startswith("source_state"):
                update = SourceBasisOptimizer(optimizer, source, run, basis)
            else:
                update = (MonomialAdamW if algorithm == "adamw" else MonomialAdam)(optimizer, source, run, basis)
        else:
            update = optimizer_for(algorithm, run)
            if arm != "ordinary_reset":
                update.load_state_dict(deepcopy(checkpoint))
        trace = []
        for step in range(WARMUP, WARMUP+CONTINUATION):
            if arm == "source_state_two_rewrites" and step == WARMUP+CONTINUATION//2:
                with torch.no_grad():
                    old = forward(run, held)
                    update.rebase(second_basis)
                    assert torch.allclose(old, forward(run, held), atol=1e-12, rtol=1e-12)
            advance(update, run, batches[step], targets[step])
            with torch.no_grad():
                test = forward(run, held)
                assert torch.isfinite(test).all()
                trace.append((test, float((test-held_target).square().mean())))
        traces[arm] = trace
    result = {}
    for arm, trace in traces.items():
        gap = max(float((a[0]-b[0]).abs().max()) for a, b in zip(trace, traces["native"], strict=True))
        if arm in ("source_state", "source_state_two_rewrites", "migrated_diagonal"):
            assert gap < 1e-11, (arm, gap)
        result[arm] = {"maximum_heldout_gap": gap, "heldout_loss": [row[1] for row in trace]}
    return result


def diagonal_obstruction():
    # Different histories can have the same old first and diagonal second
    # moments. A 45-degree coordinate mix exposes their missing correlation.
    b1, b2 = .81, .94
    rotation = torch.tensor([[1., 1.], [-1., 1.]], dtype=torch.float64)/2**.5
    old, new = [], []
    for sign in (1., -1.):
        first = torch.tensor([1., sign], dtype=torch.float64)
        history = (first, -b1*first)
        def moments(matrix):
            a, b = (matrix @ item for item in history)
            return [((1-b1)*(b1*a+b)).tolist(), ((1-b2)*(b2*a.square()+b.square())).tolist()]
        old.append(moments(torch.eye(2, dtype=torch.float64)))
        new.append(moments(rotation))
    assert old[0] == old[1] and new[0][1] != new[1][1]
    return {"old_moments": old[0], "rotated_moments": new}


def evaluate(data):
    cases = []
    for (motif, seed), state in sorted(data["models"].items()):
        factors = (state["encoder"][0], state["readout"][0])
        width = len(factors[0])
        for circuit in ("expert", "attention"):
            for algorithm in ("momentum", "adam"):
                for kind in ("monomial", "dense"):
                    rng = np.random.default_rng(79914+seed+motif*2000)
                    initial = factors
                    if circuit == "attention":
                        q, k = torch.from_numpy(rng.normal(size=(2, width, width)))/width**.5
                        initial = (q, k, *factors)
                    cases.append({"motif": motif, "seed": seed, "circuit": circuit, "optimizer": algorithm,
                                  "basis": kind, "arms": run_case(initial, rng, algorithm, kind)})
    summary = {}
    for name in ("momentum", "adam"):
        selected = [x for x in cases if x["optimizer"] == name]
        summary[name] = {"cases": len(selected),
                         "source_state_max_gap": max(x["arms"]["source_state"]["maximum_heldout_gap"] for x in selected),
                         "two_rewrites_max_gap": max(x["arms"]["source_state_two_rewrites"]["maximum_heldout_gap"]
                                                     for x in selected),
                         "copied_state_median_gap": float(np.median([x["arms"]["ordinary_copied_state"]["maximum_heldout_gap"]
                                                                    for x in selected])),
                         "reset_median_gap": float(np.median([x["arms"]["ordinary_reset"]["maximum_heldout_gap"]
                                                              for x in selected]))}
    migrated = [x["arms"]["migrated_diagonal"]["maximum_heldout_gap"] for x in cases if "migrated_diagonal" in x["arms"]]
    summary["diagonal_migration"] = {"cases": len(migrated), "max_gap": max(migrated)}
    return {"format": "visuaml-optimizer-basis-transport-v1", "warmup_steps": WARMUP,
            "continued_steps": CONTINUATION, "cases": cases, "summary": summary,
            "diagonal_obstruction": diagonal_obstruction()}


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--write", action="store_true")
    actions.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = (trained.OUT / "models.pt").read_bytes()
    result = evaluate(torch.load(BytesIO(raw), weights_only=True))
    result["archive_sha256"] = sha256(raw).hexdigest()
    if args.write:
        cases = result.pop("cases")
        header = json.dumps(result, indent=2)
        OUT.write_text(header[:-2]+',\n  "cases": [\n'+",\n".join(json.dumps(row) for row in cases)+'\n  ]\n}\n',
                       encoding="utf-8", newline="\n")
    if args.reload:
        assert result == json.loads(OUT.read_text(encoding="utf-8"))
        print(f"Reproduced {len(result['cases'])} optimizer rewrite cases.")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
