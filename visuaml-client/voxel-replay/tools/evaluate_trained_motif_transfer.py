"""Train switching networks and test whether latent interventions transfer."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import evaluate_switched_programs as study

OUT = study.OUT.parent / "trained-motif-transfer"
MOTIFS = ((("bit", (2,)), 0, 4), (("xor", (0, 3)), 5, 1), (("and", (1, 3)), 2, 6))
SEEDS = (71, 193, 283, 419, 601, 811)
SCALE = study.P-1


class LearnedNetwork(nn.Module):
    def __init__(self, width, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.width = width
        self.encoder = nn.Parameter(torch.empty(2, width, width, dtype=torch.float64))
        self.readout = nn.Parameter(torch.empty_like(self.encoder))
        self.bias = nn.Parameter(torch.zeros((2, width), dtype=torch.float64))
        self.switch = nn.Parameter(torch.randn(study.PHASES, dtype=torch.float64))
        with torch.no_grad():
            for matrix in self.encoder:
                matrix.copy_(torch.linalg.qr(torch.randn(width, width, dtype=torch.float64))[0])
            self.readout.normal_(0, .20)

    def forward(self, states, phases, temperature, hard=False):
        encoded = torch.einsum("kij,bj->bki", self.encoder, states)
        outputs = torch.einsum("kij,bkj->bki", self.readout, encoded) + self.bias
        gate = self.switch[phases]
        weight = (gate > 0).to(states.dtype) if hard else (gate/temperature).sigmoid()
        return outputs[:, 0] + weight[:, None]*(outputs[:, 1]-outputs[:, 0])

    def branch(self, phase):
        return int(self.switch[phase] > 0)


def learn(width, guard, maps, seed):
    model = LearnedNetwork(width, seed)
    rng = np.random.default_rng(seed + 19771)
    phases = torch.arange(study.PHASES).repeat_interleave(24)
    states = torch.from_numpy(rng.integers(0, study.P, (len(phases), width))).to(torch.float64)/SCALE
    # Training targets are next tensor values before modular wrapping.
    # The loss sees neither branch labels nor target matrices.
    targets = []
    for phase, vector in zip(phases.tolist(), states, strict=True):
        shift, scale, bias = maps[study.active(guard, phase)]
        targets.append(scale*vector.roll(-shift) + bias/SCALE)
    targets = torch.stack(targets)
    optimizer = torch.optim.Adam(model.parameters(), lr=.025)
    for step in range(500):
        hard = step >= 240
        prediction = model(states, phases, max(.20, 1-step/220), hard)
        loss = (prediction-targets).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    adam = deepcopy(model).eval()
    refinement = torch.optim.LBFGS(
        (model.encoder, model.readout, model.bias), max_iter=100, tolerance_grad=1e-12,
        tolerance_change=1e-16, line_search_fn="strong_wolfe",
    )

    def closure():
        refinement.zero_grad()
        error = (model(states, phases, 1., True)-targets).square().mean()
        error.backward()
        return error

    refinement.step(closure)
    with torch.no_grad():
        final_loss = float((model(states, phases, 1., True)-targets).square().mean())
    return adam, float(loss.detach()), model.eval(), final_loss


class QuantizedOracle:
    """Expose the rounded runtime only when its affine certificate is valid."""

    def __init__(self, model):
        self.model = model
        self.width = model.width
        with torch.inference_mode():
            condition = float(torch.linalg.cond(model.encoder).max())
        self.condition = condition
        self.bound = self.certify_rounding(model)
        if not self.bound < .5 or not self.condition < 1e5:
            raise ValueError(f"uncertified rounded affine map, bound {self.bound}, condition {self.condition}")

    @staticmethod
    def certify_rounding(model):
        """Bound float64 roundoff and exact affine residual on the entire cube."""
        max_bound = Fraction()
        width = model.width
        unit_roundoff = Fraction(1, 2**53)
        gamma = (4*width+8)*unit_roundoff
        for encoder, readout, bias in zip(model.encoder.tolist(), model.readout.tolist(), model.bias.tolist(), strict=True):
            columns = [[Fraction(w) for w in column] for column in zip(*encoder, strict=True)]
            for row, intercept in zip(readout, bias, strict=True):
                left = list(map(Fraction, row))
                products = [sum(x*y for x, y in zip(left, column, strict=True)) for column in columns]
                # Rounding the stored IEEE coefficients as rationals gives an
                # independent exact error interval for every integer input.
                error = [coef-round(coef) for coef in products]
                offset = Fraction(intercept)*SCALE
                bias_error = offset-round(offset)
                lo = bias_error + SCALE*sum(min(0, e) for e in error)
                hi = bias_error + SCALE*sum(max(0, e) for e in error)
                magnitude = (abs(offset)+SCALE*sum(abs(x*y) for column in columns
                                                    for x, y in zip(left, column, strict=True)))
                # Standard gamma bound for the two dot products plus bias.
                # The additive term also covers subnormal intermediates.
                underflow = SCALE*(width+1)**2*(1+sum(map(abs, left)))/2**1022
                slack = gamma/(1-gamma)*magnitude+underflow
                max_bound = max(max_bound, abs(lo)+slack, abs(hi)+slack)
        # Round upward so the threshold and published bound stay conservative.
        return float(np.nextafter(float(max_bound), np.inf))

    def step(self, phase, state):
        vector = torch.as_tensor(state, dtype=torch.float64)/SCALE
        k = self.model.branch(phase)
        output = self.model.readout[k] @ (self.model.encoder[k] @ vector) + self.model.bias[k]
        return (phase+1) % study.PHASES, (SCALE*output).round().to(torch.int64).remainder(study.P).numpy()


def transfer(left, right, seed):
    """Predict paired interventions before evaluating the target readout."""
    rng = np.random.default_rng(seed)
    algebra_errors, index_errors, control_errors = [], [], []
    quantized = {"transport": 0, "index": 0, "scaled_index": 0}
    live_matches = dict.fromkeys(quantized, 0)
    near_rounding_boundary = 0
    example = None
    count = 0
    for phase in range(study.PHASES):
        a, b = left.branch(phase), right.branch(phase)
        source_basis, target_basis = left.encoder[a], right.encoder[b]
        # Solve for the external perturbation represented by a source edit.
        # Target output weights here are used only after predicting the edit.
        for _ in range(4):
            vector = torch.from_numpy(rng.integers(0, study.P, left.width)).to(torch.float64)/SCALE
            unit = int(rng.integers(left.width))
            source = source_basis @ vector
            target = target_basis @ vector
            source_delta = torch.zeros_like(source)
            source_delta[unit] = -source[unit]
            canonical = torch.linalg.solve(source_basis, source_delta)
            transported = target_basis @ canonical
            direct = torch.zeros_like(target)
            direct[unit] = -target[unit]
            gain = target_basis[:, unit].norm()/source_basis[:, unit].norm()
            control = source_delta*gain
            expected = left.readout[a] @ source_delta*SCALE
            source_before = (left.readout[a] @ source + left.bias[a])*SCALE
            source_after = (left.readout[a] @ (source+source_delta) + left.bias[a])*SCALE
            source_observed = (source_after.round()-source_before.round()).remainder(study.P)
            target_before = right.readout[b] @ target + right.bias[b]
            errors, actual = [], {}
            for name, edit in (("transport", transported), ("index", direct), ("scaled_index", control)):
                target_after = right.readout[b] @ (target+edit) + right.bias[b]
                result = (target_after-target_before)*SCALE
                target_observed = ((target_after*SCALE).round()-(target_before*SCALE).round()).remainder(study.P)
                actual[name] = target_observed.tolist()
                live_matches[name] += int(torch.equal(target_observed, source_observed))
                errors.append(float((result-expected).abs().max()))
                quantized[name] += int(torch.equal(result.round(), expected.round()))
            distance = float((expected-(expected.floor()+.5)).abs().min())
            if distance <= errors[0]:
                near_rounding_boundary += 1
            algebra_errors.append(errors[0])
            index_errors.append(errors[1])
            control_errors.append(errors[2])
            count += 1
            if example is None and errors[1] > 1:
                example = {"phase": phase, "source_branch": a, "target_branch": b, "source_unit": unit,
                           "input": (vector*SCALE).tolist(), "source_edit": source_delta.tolist(),
                           "target_edit": transported.tolist(), "canonical_edit": canonical.tolist(),
                           "predicted_output_delta": expected.tolist(), "errors": errors,
                           "source_integer_delta": source_observed.tolist(), "target_integer_deltas": actual,
                           "hyperedges": [
                               {"operation": "Decode source edit", "inputs": ["source_edit"],
                                "outputs": ["canonical_edit"]},
                               {"operation": "Encode target edit", "inputs": ["canonical_edit"],
                                "outputs": ["target_edit"]},
                               {"operation": "Measure target response", "inputs": ["input", "target_edit"],
                                "outputs": ["target_integer_deltas"]},
                           ]}
    return {"cases": count, "transport_median": float(np.median(algebra_errors)),
            "transport_max": max(algebra_errors), "index_median": float(np.median(index_errors)),
            "scaled_index_median": float(np.median(control_errors)), "rounded_delta_matches": quantized,
            "live_integer_delta_matches": live_matches,
            "near_rounding_boundary": near_rounding_boundary, "example": example}


def evaluate(models, train_records):
    bank = Counter()
    policy = torch.jit.load(str(study.OUT / "policy.pt"))
    models_by_motif = {}
    with torch.inference_mode():
        for (motif, seed), model in models.items():
            record = train_records[motif, seed]
            try:
                oracle = QuantizedOracle(model)
            except ValueError as issue:
                record["excluded"] = str(issue)
                continue
            instrument = study.Instrument(oracle, 38271+seed)
            candidate, receipt = study.run(instrument, bank, study.BUDGET, policy, certificate_guard=True)
            record.update(rounding_bound=oracle.bound, condition=oracle.condition, discovery=receipt)
            if candidate is None:
                continue
            study.verify_rollouts(oracle, candidate, 16921+seed)
            found = study.RULES[candidate]
            g, low, high = MOTIFS[motif]
            expected = (study.GUARDS.index(g), low, high)
            record["matches_target"] = found == expected
            if found != expected:
                continue
            key = study.template(found)
            bank[key] += 1
            models_by_motif.setdefault(motif, []).append((seed, model))
        pairs = []
        for motif, matching in models_by_motif.items():
            for (a, left), (b, right) in combinations(matching, 2):
                result = transfer(left, right, 754369+a*1000+b)
                pairs.append(dict(result, motif=motif, source=a, target=b))
    return {"training": [dict(record, motif=motif, seed=seed) for (motif, seed), record in train_records.items()],
            "catalog": [{"template": key, "sources": value} for key, value in bank.items()], "pairs": pairs}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--write", action="store_true")
    commands.add_argument("--reload", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    archive = OUT / "models.pt"
    models, initial_models, training = {}, {}, {}
    if opts.reload:
        prior = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
        raw = archive.read_bytes()
        assert sha256(raw).hexdigest() == prior["archive_sha256"]
        state = torch.load(BytesIO(raw), weights_only=True)
    else:
        state = {"models": {}, "initial_models": {}, "losses": {}}
    for motif, (guard, low, high) in enumerate(MOTIFS):
        width = 6+motif*2
        for seed in SEEDS:
            key = (motif, seed)
            if opts.reload:
                model = LearnedNetwork(width, seed)
                initial = LearnedNetwork(width, seed)
                model.load_state_dict(state["models"][key])
                initial.load_state_dict(state["initial_models"][key])
                initial_loss, loss = state["losses"][key]
            else:
                initial, initial_loss, model, loss = learn(
                    width, guard, (study.MAPS[low], study.MAPS[high]), seed+1000*motif
                )
                state["models"][key] = model.state_dict()
                state["initial_models"][key] = initial.state_dict()
                state["losses"][key] = (initial_loss, loss)
            initial_models[key] = initial.eval()
            models[key] = model.eval()
            training[key] = {"loss": loss, "initial_loss": initial_loss, "width": width}
    for key, model in initial_models.items():
        training[key]["initial_rounding_bound"] = QuantizedOracle.certify_rounding(model)
    receipt = evaluate(models, training)
    if not opts.reload:
        blob = BytesIO()
        torch.save(state, blob)
        raw = blob.getvalue()
    receipt["archive_sha256"] = sha256(raw).hexdigest()
    # Wall-clock search time is measured separately and omitted from replay equality.
    for row in receipt["training"]:
        if "discovery" in row:
            row["discovery"].pop("ns")
    if opts.reload:
        assert json.loads(json.dumps(receipt)) == prior
        print("Saved weights reproduced the catalog, all search traces and all intervention results.")
    if opts.write:
        OUT.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(raw)
        (OUT / "results.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "trained": len(training),
        "certified_rounding_before_refinement": sum(row["initial_rounding_bound"] < .5 for row in training.values()),
        "worst_refined_rounding_bound": max(row.get("rounding_bound", 0) for row in receipt["training"]), "harvested": sum(bank["sources"] for bank in receipt["catalog"]),
        "catalog": receipt["catalog"], "transfer_pairs": len(receipt["pairs"]),
        "cases": sum(row["cases"] for row in receipt["pairs"]),
        "largest_transport_error": max(row["transport_max"] for row in receipt["pairs"]),
        "near_rounding_boundary": sum(row["near_rounding_boundary"] for row in receipt["pairs"]),
        "live_integer_delta_matches": {key: sum(row["live_integer_delta_matches"][key] for row in receipt["pairs"])
                                       for key in ("transport", "index", "scaled_index")},
        "exact_rounded_delta_matches": {key: sum(row["rounded_delta_matches"][key] for row in receipt["pairs"])
                                        for key in ("transport", "index", "scaled_index")},
    }, indent=2))


if __name__ == "__main__":
    main()
