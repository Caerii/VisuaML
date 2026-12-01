"""Harvest the same dynamical motifs from differently wired tensor networks."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import evaluate_switched_programs as study

OUT = study.OUT.parent / "network-motif-harvest.json"
REALIZATIONS = ("direct", "factored", "sign-split")
MOTIFS = (("and", 0, 3), ("xor", 4, 1), ("bit", 6, 7))


def linear(weight, bias=None):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(weight)
        if bias is not None:
            layer.bias.copy_(bias)
    return layer


class Circuit(nn.Module):
    def __init__(self, width, spec, realization, seed):
        super().__init__()
        shift, scale, bias = spec
        identity = torch.eye(width, dtype=torch.float64)
        target = identity[(torch.arange(width)+shift) % width]*scale
        bias_vector = torch.full((width,), bias, dtype=torch.float64)
        if realization == "direct":
            hidden = identity
            readout = target
        else:
            order = torch.from_numpy(np.random.default_rng(seed).permutation(width))
            hidden = identity[order]
            readout = target @ hidden.T
        self.split = realization == "sign-split"
        self.hidden = linear(hidden)
        if self.split:
            # The final two units carry equal values and cancel at the output.
            # Patching them separately and jointly distinguishes a circuit from
            # a list of individually influential activations.
            duplicate = readout[:, :1]
            readout = torch.cat((readout, -readout, duplicate, -duplicate), dim=1)
        self.output = linear(readout, bias_vector)

    def forward(self, vector, zero_units=()):
        encoded = self.hidden(vector)
        if self.split:
            positive = encoded.relu()
            encoded = torch.cat((positive, (-encoded).relu(), positive[:1], positive[:1]))
        if zero_units:
            encoded = encoded.clone()
            encoded[list(zero_units)] = 0
        return self.output(encoded)


class RecurrentNetwork(nn.Module):
    """Exact integral network with a phase register and two conditional circuits."""

    def __init__(self, program, realization, seed):
        super().__init__()
        self.width = program.width
        self.guard = program.guard
        self.realization = realization
        self.branches = nn.ModuleList([
            Circuit(program.width, program.low, realization, seed),
            Circuit(program.width, program.high, realization, seed+1),
        ])

    def forward(self, phase, state, patch_branch=None, zero_units=()):
        branch = int(study.active(self.guard, phase))
        # Execute both branches. The switch determines which output propagates.
        outputs = [module(state, zero_units if i == patch_branch else ())
                   for i, module in enumerate(self.branches)]
        return (phase+1) % study.PHASES, outputs[branch].remainder(study.P)

    def step(self, phase, state):
        next_phase, output = self(phase, torch.as_tensor(state, dtype=torch.float64))
        return next_phase, output.to(torch.int64).numpy()


def intervention(network):
    """Compare an active branch patch, inactive branch control, and joint edit."""
    phase = next(p for p in range(study.PHASES) if study.active(network.guard, p))
    state = torch.arange(1, network.width+1, dtype=torch.float64) % study.P
    _, baseline = network(phase, state)
    circuit = network.branches[1]
    if network.realization == "sign-split":
        a, b = 2*network.width, 2*network.width+1
        _, first = network(phase, state, 1, (a,))
        _, second = network(phase, state, 1, (b,))
        _, joined = network(phase, state, 1, (a, b))
        _, inactive = network(phase, state, 0, (a,))
        preactivation = circuit.hidden(state)[0].relu()
        predicted_delta = (-preactivation*circuit.output.weight[:, a]).remainder(study.P)
        observed_delta = (first-baseline).remainder(study.P)
        assert torch.equal(predicted_delta, observed_delta)
        assert torch.count_nonzero(observed_delta) == 1
        assert torch.equal((second-baseline).remainder(study.P), (-observed_delta).remainder(study.P))
        assert torch.equal(joined, baseline) and torch.equal(inactive, baseline)
        return {
            "phase": phase, "input": state.tolist(), "units": [a, b],
            "before": baseline.tolist(), "first_patch": first.tolist(), "second_patch": second.tolist(),
            "joint_patch": joined.tolist(), "inactive_patch": inactive.tolist(),
            "predicted_first_delta": predicted_delta.tolist(),
            "nodes": [{"id": key} for key in ("activation-a", "activation-b", "branch-output", "selected-output")],
            "hyperedges": [
                {"operation": "Combine the two cancelling contributions", "inputs": ["activation-a", "activation-b"],
                 "outputs": ["branch-output"]},
                {"operation": "Route through the active branch", "inputs": ["branch-output"], "outputs": ["selected-output"]},
            ],
        }
    _, edited = network(phase, state, 1, (0,))
    _, inactive = network(phase, state, 0, (0,))
    observed_delta = (edited-baseline).remainder(study.P)
    predicted_delta = (-circuit.hidden(state)[0]*circuit.output.weight[:, 0]).remainder(study.P)
    assert torch.equal(observed_delta, predicted_delta)
    assert torch.count_nonzero(observed_delta) == 1 and torch.equal(inactive, baseline)
    return {"phase": phase, "input": state.tolist(), "unit": 0, "before": baseline.tolist(),
            "active_patch": edited.tolist(), "inactive_patch": inactive.tolist(),
            "predicted_delta": predicted_delta.tolist()}


def evaluate(policy):
    rng = np.random.default_rng(667312)
    bank = {}
    runs = []
    for case, (repeat, realization, motif) in enumerate(product(range(2), REALIZATIONS, MOTIFS)):
        # New bit assignment and width even when the underlying motif is shared.
        program = study.make_program(motif, 7+case%8, rng)
        network = RecurrentNetwork(program, realization, 7501+case).eval()
        instrument = study.Instrument(network, 67003+case)
        prior = Counter({key: len(sources) for key, sources in bank.items()})
        arms = {}
        for name, chooser in (("symbolic", None), ("transformer", policy)):
            for tracking, catalog in (("cold", Counter()), ("shared", prior)):
                result, receipt = study.run(instrument, catalog, study.BUDGET, chooser, certificate_guard=True)
                if result is not None:
                    study.verify_rollouts(network, result, 6193+case)
                    assert study.template(study.RULES[result]) == motif
                arms[f"{name}_{tracking}"] = receipt
        # Grow from at most one certified discovery per source network.
        checked = arms["symbolic_shared"]["accepted"]
        assert checked is not None, (case, realization, motif)
        source = f"network-{case}"
        previous_sources = bank.setdefault(study.template(study.RULES[checked]), [])
        runs.append({"network": source, "realization": realization, "width": network.width, "repeat": repeat,
                     "template": motif, "prior_sources": previous_sources[:], "rule": study.RULES[checked],
                     "intervention": intervention(network), "arms": arms})
        previous_sources.append(source)
    totals = {arm: study.summary([row["arms"][arm] for row in runs]) for arm in runs[0]["arms"]}
    catalog = [{"template": key, "sources": sources} for key, sources in bank.items()]
    assert len(catalog) == len(MOTIFS) and all(len(entry["sources"]) == 6 for entry in catalog)
    return {"catalog": catalog, "networks": runs, "totals": totals}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--write", action="store_true")
    commands.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    artifact = (study.OUT / "policy.pt").read_bytes()
    with torch.inference_mode():
        policy = torch.jit.load(str(study.OUT / "policy.pt"))
        receipt = evaluate(policy)
    receipt["policy_sha256"] = sha256(artifact).hexdigest()
    if args.write:
        OUT.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        assert saved["policy_sha256"] == receipt["policy_sha256"]
        checked = json.loads(json.dumps(receipt))
        assert checked["catalog"] == saved["catalog"]
        for actual, expected in zip(checked["networks"], saved["networks"], strict=True):
            assert actual["intervention"] == expected["intervention"]
            for arm in actual["arms"]:
                assert actual["arms"][arm]["events"] == expected["arms"][arm]["events"]
        print(f"Reproduced {len(checked['networks'])*4} discovery traces and {len(checked['networks'])} intervention traces.")
    print(json.dumps(receipt["totals"], indent=2))


if __name__ == "__main__":
    main()
