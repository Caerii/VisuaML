"""Choose same-effect edits with less behavioral residue after a partial reset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn


KINDS = ("rnn", "gru", "lstm")
SEEDS = (17, 43, 89)
PORT = 4
WIDTH = 12
DOSES = (.10, .80)
TRIALS = 32
HISTORY = 8
INTERLUDE = 4
FUTURE = 3
INPUTS = 3


class Network(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        cells = {"rnn": nn.RNNCell, "gru": nn.GRUCell, "lstm": nn.LSTMCell}
        self.cell = cells[kind](INPUTS, WIDTH)
        self.read = nn.Linear(WIDTH, 2)

    def empty(self, batch):
        width = 2 * WIDTH if self.kind == "lstm" else WIDTH
        return self.read.weight.new_zeros(batch, width)

    def advance(self, state, inputs):
        for token in inputs.unbind(-2):
            if self.kind == "lstm":
                state = torch.cat(self.cell(token, state.split(WIDTH, dim=-1)), dim=-1)
            else:
                state = self.cell(token, state)
        return state

    def output(self, state):
        return self.read(state[..., :WIDTH])


def stream(rng, count, length, scale=1, dtype=torch.float32):
    return scale * torch.randn(count, length, INPUTS, generator=rng, dtype=dtype)


def teacher(inputs):
    # A stable teacher with unequal decay and a cross-coordinate dependency.
    state = inputs.new_zeros((*inputs.shape[:-2], INPUTS))
    outputs = []
    for token in inputs.unbind(-2):
        p, q, r = state.unbind(-1)
        state = torch.tanh(torch.stack((.74*p+.18*q, .43*q-.27*r, .60*r+.31*p), -1) + token*.65)
        outputs.append(torch.stack((state[..., 0]+.4*state[..., 2], state[..., 1]-.3*state[..., 0]), -1))
    return torch.stack(outputs, -2)


def fit(kind, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    net = Network(kind)
    optimizer = torch.optim.Adam(net.parameters(), lr=.011)

    def predict(inputs):
        state = net.empty(len(inputs))
        predictions = []
        for token in inputs.split(1, dim=1):
            state = net.advance(state, token)
            predictions.append(net.output(state))
        return torch.stack(predictions, dim=1)

    for _ in range(220):
        inputs = stream(rng, 32, HISTORY + INTERLUDE + FUTURE)
        optimizer.zero_grad()
        (predict(inputs) - teacher(inputs)).square().mean().backward()
        optimizer.step()

    # Separate validation stream, including the larger amplitude used for the held-out future.
    with torch.no_grad():
        inputs = stream(rng, 128, HISTORY + INTERLUDE + FUTURE, scale=1.25)
        expected = teacher(inputs)
        relative_rmse = float((predict(inputs) - expected).norm() / expected.norm())
    return net.eval().double().requires_grad_(False), relative_rmse


def write(state, delta):
    return torch.cat((state[..., :PORT] + delta, state[..., PORT:]), dim=-1)


def reset(edited, reference):
    return torch.cat((reference[..., :PORT], edited[..., PORT:]), dim=-1)


def read_trajectory(net, state, future):
    outputs = [net.output(state)]
    for token in future.split(1, dim=-2):
        state = net.advance(state, token)
        outputs.append(net.output(state))
    return torch.cat(outputs, dim=-1)


def response(net, initial, suffix, future):
    reference = net.advance(initial, suffix)

    def measure(delta):
        edited = net.advance(write(initial, delta), suffix)
        restored = reset(edited, reference)
        state = restored[..., PORT:] - reference[..., PORT:]
        behavior = read_trajectory(net, restored, future) - read_trajectory(net, reference, future)
        return state, behavior

    return measure


def propose(reader, response_matrix, dose):
    """Minimize linearized leakage with equality on the target and a shared norm cap."""
    unit = reader / reader.norm()
    minimum = dose * unit
    gram = response_matrix.T @ response_matrix
    ridge = .01 * gram.trace() / len(unit) + 1e-12
    solution = torch.linalg.solve(gram + ridge * torch.eye(len(unit), dtype=gram.dtype), unit)
    direction = dose * solution / (unit @ solution)
    adjustment = direction - minimum
    # The adjustment is orthogonal to the minimum-norm feasible edit.
    limit = dose * (1.5**2 - 1)**.5
    return minimum + adjustment * min(1., limit / max(float(adjustment.norm()), 1e-15))


def trial(net, inputs, doses):
    history, suffix, planned, heldout, other_suffix = inputs
    initial = net.advance(net.empty(1), history).squeeze(0)
    fit_response = response(net, initial, suffix, planned)
    tests = {"planned": fit_response, "unseen_future": response(net, initial, suffix, heldout),
             "unseen_suffix": response(net, initial, other_suffix, heldout)}
    start = perf_counter()
    probe = initial.new_zeros(PORT)
    j_state, j_behavior = torch.autograd.functional.jacobian(fit_response, probe, vectorize=True)
    tangent_seconds = perf_counter() - start
    reader = net.read.weight[0, :PORT]
    scores = {}
    for dose in doses:
        start = perf_counter()
        choices = {"aligned": dose * reader / reader.norm(), "state": propose(reader, j_state, dose),
                   "behavior": propose(reader, j_behavior, dose)}
        solve_seconds = perf_counter() - start
        expected = float(dose * reader.norm())
        rows = {}
        for name, delta in choices.items():
            actual, immediate_guard = (net.output(write(initial, delta)) - net.output(initial)).tolist()
            if abs(actual-expected) > 1e-11 or float(delta.norm()) > 1.5*dose + 1e-11:
                raise RuntimeError("An edit missed the target effect or exceeded the shared write budget.")
            results = {}
            for key, evaluate in tests.items():
                state, behavior = evaluate(delta)
                results[key] = {"state_l2": float(state.norm()), "output_l2": float(behavior.norm())}
            rows[name] = {"target": actual, "immediate_guard": immediate_guard, "norm": float(delta.norm()),
                          "linear_output_l2": float((j_behavior @ delta).norm()), "reset": results}
        scores[str(dose)] = {"arms": rows, "solve_seconds": solve_seconds}
    return {"dose": scores, "tangent_seconds": tangent_seconds}


def run():
    torch.set_num_threads(2)
    models = []
    for kind in KINDS:
        for seed in SEEDS:
            net, fit_error = fit(kind, seed)
            rng = torch.Generator().manual_seed(20_026 + seed)
            streams = [stream(rng, TRIALS, size, scale, torch.float64) for size, scale in (
                (HISTORY, 1.), (INTERLUDE, 1.), (FUTURE, 1.), (FUTURE, 1.5), (INTERLUDE, 1.5),
            )]
            traces = [trial(net, data, DOSES) for data in zip(*streams, strict=True)]
            models.append({"architecture": kind, "seed": seed, "validation_relative_rmse": fit_error,
                           "trials": traces})
            print(kind, seed, f"validation relative RMSE {fit_error:.3f}", flush=True)
    return {"torch": torch.__version__, "port": PORT, "width": WIDTH, "doses": DOSES,
            "models": models, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
