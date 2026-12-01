"""Discover which intervention effects survive transfer to a different circuit."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_trained_motif_transfer as trained

OUT = trained.OUT.parent / "observable-intervention-transfer.json"
OBSERVED_STEPS = (1, 2, 4, 8, 16, 24, 32)
HORIZON = 96
RANK_TOL = .005
MATCH_TOL = .012
PORT_RADIUS = 4.
FAMILIES = ("shared", "silent_extra", "delayed_private", "restricted_port")


class Circuit:
    """Replay a trained switch circuit inside a larger, differently wired state."""

    def __init__(self, model, extra, seed, private):
        self.model = model
        self.width = model.width
        self.hidden = model.width+extra
        self.private = private
        basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(self.hidden, self.hidden)))
        self.layout = torch.from_numpy(basis)
        self.public_port = self.layout[:, :self.width]

    def step(self, phase, hidden):
        physical = hidden @ self.layout
        branch = self.model.branch(phase)
        state = physical[..., :self.width] @ self.model.encoder[branch].T
        updated = torch.zeros_like(physical)
        updated[..., :self.width] = state @ self.model.readout[branch].T + self.model.bias[branch]
        # Slot width is an impulse buffer. Its effect appears one step later.
        updated[..., self.width+1] = physical[..., self.width] if self.private else 0.
        return updated @ self.layout.T

    def measure(self, hidden):
        physical = hidden @ self.layout
        first = physical[..., 0]
        private = physical[..., self.width+1] if self.private else torch.zeros_like(first)
        return torch.stack((first, physical[..., 1], private), dim=-1)

    def replay(self, phase, hidden, steps):
        outputs = []
        for step in range(steps):
            outputs.append(self.measure(hidden))
            hidden = self.step((phase+step) % trained.study.PHASES, hidden)
        return torch.stack(outputs)


def response(circuit, phase, baseline, pulse, steps):
    normal = circuit.replay(phase, baseline, steps)
    return (circuit.replay(phase, baseline+pulse, steps)-normal).numpy()


def fit(operator, effect):
    """Return the minimal-norm visible match and an obstruction if any."""
    left, singular, right = np.linalg.svd(operator, full_matrices=False)
    active = singular > RANK_TOL
    basis = left[:, active]
    coefficients = right[active].T @ ((basis.T @ effect)/singular[active])
    residual = effect-operator @ coefficients
    if np.linalg.norm(residual) > MATCH_TOL:
        witness = residual/np.linalg.norm(residual)
    else:
        witness = None
    return coefficients, witness, int(active.sum())


def select_port(circuit, kind, phase, base):
    if kind != "restricted_port":
        return circuit.public_port, None
    # Exclude a visible direction so this is a meaningful test of intervention
    # access rather than a test of a naturally unobservable coordinate.
    full = observe_port(circuit, phase, base, circuit.public_port, 8)
    # Leave out every direction that immediately moves the first sensor.
    missing = np.flatnonzero(np.abs(full[0]) > .5)
    assert len(missing) == 1
    keep = [i for i in range(circuit.width) if i not in missing]
    return circuit.public_port[:, keep], int(missing[0])


def observe_port(circuit, phase, base, port, steps):
    normal = circuit.replay(phase, base, steps)
    edited = circuit.replay(phase, base+port.T, steps)
    return (edited-normal[:, None, :]).transpose(1, 2).reshape(steps*3, port.shape[1]).numpy()


def pulse_for(circuit, kind, blocked, rng):
    physical = torch.zeros(circuit.hidden, dtype=torch.float64)
    value = rng.normal(size=circuit.width)*.22
    physical[:circuit.width] = torch.from_numpy(value)
    if kind == "restricted_port":
        physical[blocked] = .8
    if kind == "silent_extra":
        physical[circuit.width+2] = .85
    if kind == "delayed_private":
        physical[circuit.width] = .85
    return circuit.layout @ physical, physical


def evaluate_case(source, target, kind, phase, rng):
    # Fit with unit pulses at one base state, then transfer a different pulse
    # amplitude at a separately sampled state and continue beyond the fit window.
    probe_base = target.public_port @ torch.zeros(target.width, dtype=torch.float64)
    clean_state = torch.from_numpy(rng.random(target.width))
    source_base, target_base = source.public_port @ clean_state, target.public_port @ clean_state
    port, blocked = select_port(target, kind, phase, probe_base)
    operator = observe_port(target, phase, probe_base, port, max(OBSERVED_STEPS))
    source_pulse, physical = pulse_for(source, kind, blocked, rng)
    desired = response(source, phase, source_base, source_pulse, HORIZON)
    rows = []
    for steps in OBSERVED_STEPS:
        length = steps*3
        matrix, wanted = operator[:length], desired[:steps].ravel()
        weights, witness, rank = fit(matrix, wanted)
        assert np.linalg.norm(weights) <= PORT_RADIUS
        transported = port @ torch.from_numpy(weights)
        result = response(target, phase, target_base, transported, HORIZON)
        obstruction = None
        if witness is not None:
            lower_error = float(witness @ wanted)
            leakage_norm = float(np.linalg.norm(witness @ matrix))
            # Unit witness implies a bound on Euclidean output error for all
            # port edits of norm <= PORT_RADIUS under the affine model.
            euclidean_bound = lower_error-PORT_RADIUS*leakage_norm
            max_coordinate_bound = euclidean_bound/float(np.linalg.norm(witness, ord=1))
            # Check an independently routed combination, at a different
            # amplitude and base, against the same separating measurement.
            test = response(target, phase, target_base,
                            port @ torch.from_numpy(rng.normal(size=port.shape[1])*.3), steps)
            independent_check = float(witness @ test.ravel())
            if max_coordinate_bound > MATCH_TOL and abs(independent_check) < RANK_TOL:
                obstruction = {"max_coordinate_lower_bound": max_coordinate_bound, "source_score": lower_error,
                               "witness": witness.tolist(), "port_leakage_norm": leakage_norm,
                               "independent_probe": independent_check}
        rows.append({
            "fit_steps": steps, "rank": rank,
            "public_max_error": float(np.max(np.abs(result[:, :2]-desired[:, :2]))),
            "transport_norm": float(np.linalg.norm(weights)),
            "fit_max_error": float(np.max(np.abs(result[:steps]-desired[:steps]))),
            "heldout_max_error": float(np.max(np.abs(result[steps:]-desired[steps:]))),
            "transport": transported.tolist(), "effect": result.tolist(), "obstruction": obstruction,
        })
    naive = torch.zeros(target.hidden, dtype=torch.float64)
    copied = min(source.hidden, target.hidden)
    naive[:copied] = source_pulse[:copied]
    # Keep the same intervention access as the solver.
    naive = port @ (port.T @ naive)
    assert float(naive.norm()) <= PORT_RADIUS
    naive_result = response(target, phase, target_base, naive, HORIZON)
    full_port_result = None
    if kind in ("restricted_port", "delayed_private"):
        window = max(OBSERVED_STEPS)
        wider = target.layout if kind == "delayed_private" else target.public_port
        wider_operator = observe_port(target, phase, probe_base, wider, window)
        weights, witness, _ = fit(wider_operator, desired[:window].ravel())
        assert np.linalg.norm(weights) <= PORT_RADIUS
        result = response(target, phase, target_base, wider @ torch.from_numpy(weights), HORIZON)
        full_port_result = {"fit_max_error": float(np.max(np.abs(result[:window]-desired[:window]))),
                            "heldout_max_error": float(np.max(np.abs(result[window:]-desired[window:]))),
                            "residual_detected": witness is not None}
    return {
        "family": kind, "phase": phase, "blocked_coordinate": blocked,
        "source_hidden": source.hidden, "target_hidden": target.hidden, "port_width": port.shape[1],
        "base_state": clean_state.tolist(), "source_edit": source_pulse.tolist(),
        "source_off_port_norm": float(physical[source.width:].norm()), "source_effect": desired.tolist(),
        "naive_error": float(np.max(np.abs(naive_result-desired))), "naive_effect": naive_result.tolist(),
        "runs": rows, "wider_port": full_port_result,
    }


def summarize(records):
    result = {}
    for kind in FAMILIES:
        selected = [case for case in records if case["family"] == kind]
        rows = [[record["runs"][i] for record in selected] for i in range(len(OBSERVED_STEPS))]
        result[kind] = {
            "count": len(selected),
            "per_fit_horizon": {
                steps: {
                    "fit_matches": sum(r["fit_max_error"] < MATCH_TOL for r in batch),
                    "heldout_matches": sum(r["heldout_max_error"] < MATCH_TOL for r in batch),
                    "both_match": sum(max(r["fit_max_error"], r["heldout_max_error"]) < MATCH_TOL for r in batch),
                    "obstructions": sum(r["obstruction"] is not None for r in batch),
                    "median_heldout_error": float(np.median([r["heldout_max_error"] for r in batch])),
                }
                for steps, batch in zip(OBSERVED_STEPS, rows, strict=True)
            },
            "public_projection_matches": sum(record["runs"][-1]["public_max_error"] < MATCH_TOL for record in selected),
            "index_matches": sum(record["naive_error"] < MATCH_TOL for record in selected),
            "wider_port_matches": sum(
                case["wider_port"] is not None and
                max(case["wider_port"]["fit_max_error"], case["wider_port"]["heldout_max_error"]) < MATCH_TOL
                for case in selected
            ),
        }
    return result


def retain_evidence(case, detailed):
    encoded = json.dumps(case, separators=(",", ":")).encode()
    case["full_trace_sha256"] = sha256(encoded).hexdigest()
    if not detailed:
        for key in ("source_effect", "naive_effect", "source_edit", "base_state"):
            case.pop(key)
        for trial in case["runs"]:
            for key in ("transport", "effect"):
                trial.pop(key)
            if trial["obstruction"] is not None:
                trial["obstruction"].pop("witness")
    return case


def evaluate(archive):
    models = {}
    for (motif, seed), state in archive["models"].items():
        model = trained.LearnedNetwork(6+2*motif, seed)
        model.load_state_dict(state)
        models[motif, seed] = model.eval()
    records = []
    for motif, pair, sample, family in product(range(3), range(6), range(3), FAMILIES):
        left = trained.SEEDS[pair]
        right = trained.SEEDS[(pair+1) % len(trained.SEEDS)]
        seed = 180510+motif*10000+pair*100+sample
        rng = np.random.default_rng(seed)
        source = Circuit(models[motif, left], 3, seed+520001, private=True)
        target = Circuit(models[motif, right], 4+pair%2, seed+630005, private=False)
        phase = int(rng.integers(trained.study.PHASES))
        case = evaluate_case(source, target, family, phase, rng)
        evidence = retain_evidence(case, detailed=sample == 0 and pair == 0)
        records.append(dict(evidence, motif=motif, source=left, target=right, sample=sample))
    return records


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    artifact = (trained.OUT / "models.pt").read_bytes()
    with torch.inference_mode():
        records = evaluate(torch.load(trained.OUT / "models.pt", weights_only=True))
    summary = summarize(records)
    document = {"model_archive_sha256": sha256(artifact).hexdigest(), "horizon": HORIZON,
                "rank_cutoff": RANK_TOL, "match_tolerance": MATCH_TOL, "witness_port_radius": PORT_RADIUS,
                "summary": summary, "cases": records}
    if args.write:
        compact = ",\n".join(json.dumps(row) for row in records)
        header = json.dumps({k: v for k, v in document.items() if k != "cases"}, indent=2)
        OUT.write_text(header[:-2]+',\n  "cases": [\n'+compact+'\n  ]\n}\n', encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        assert saved == json.loads(json.dumps(document))
        print(f"Reproduced {len(records)} intervention cases with {len(OBSERVED_STEPS)} fit horizons.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
