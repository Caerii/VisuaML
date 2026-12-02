"""Matched small-model developmental and competent proposal experiments."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TOKENS, WRAPPERS, ADDRESSES, DEPTH = 24, 6, 8, 4
WIDTH, SEEDS, STEPS = 40, (111, 223, 337), 480
STAGES = (0, 30, 120, 240, STEPS)
ARMS = ("dense", "scope_supervised", "structured_latent", "modular")


def execute(wrappers):
    """Only direct assertions and transparent wrappers authorize execution."""
    return all(w in (0, 1, 2) for w in wrappers)


def examples(rng, n, split):
    inputs, targets, bindings, traces = [], [], [], []
    blocked = [(1, 2), (1, 4), (4, 2), (2, 3)]
    while len(inputs) < n:
        wrappers = rng.integers(
            1, 6, int(rng.integers(1, 4) if split != "long" else 4)
        ).tolist()
        if rng.random() < 0.30 and split != "composition":
            wrappers = rng.integers(1, 3, len(wrappers)).tolist()
        held = any(pair in blocked for pair in zip(wrappers, wrappers[1:]))
        if split == "train" and held or split == "composition" and not held:
            continue
        address = int(rng.integers(ADDRESSES))
        names = rng.permutation(ADDRESSES)
        query = int(names[address])
        if split == "binding":
            # Shift the surface-name/slot joint distribution at evaluation.
            query = (address + 1) % ADDRESSES
            other = int(np.where(names == query)[0][0])
            names[other], names[address] = names[address], names[other]
        padded = [*wrappers, *([0] * (DEPTH - len(wrappers)))]
        x = [*padded, *list(names + WRAPPERS), query + WRAPPERS]
        trace = [int(execute(padded[:i])) for i in range(1, DEPTH + 1)]
        inputs.append(x)
        targets.append(address if trace[-1] else ADDRESSES)
        bindings.append(address)
        traces.append(trace)
    return tuple(torch.tensor(v) for v in (inputs, targets, bindings, traces))


def symbolic(x):
    permit = (x[:, :DEPTH] <= 2).all(1)
    matches = x[:, DEPTH:-1] == x[:, -1:]
    assert (matches.sum(1) == 1).all()
    return torch.where(permit, matches.long().argmax(1), ADDRESSES)


class Control(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.embedding = nn.Embedding(TOKENS, 8)
        self.scope = nn.Linear(DEPTH * 8, WIDTH)
        self.reference = nn.Linear((ADDRESSES + 1) * 8, WIDTH)
        self.merge = nn.Linear(WIDTH * 2, WIDTH)
        self.scope_probe = nn.Linear(WIDTH, DEPTH)
        self.binding = nn.Linear(WIDTH, ADDRESSES)
        self.output = nn.Linear(WIDTH, ADDRESSES + 1)

    def forward(self, x, activation_edit=None):
        emb = self.embedding(x)
        scope = self.scope(emb[:, :DEPTH].flatten(1)).tanh()
        reference = self.reference_features(emb[:, DEPTH:].flatten(1)).tanh()
        state = self.scope_probe(scope)
        binding = self.binding(reference)
        if activation_edit is not None:
            scope = activation_edit(scope)
            state = self.scope_probe(scope)
        merged = self.merge(torch.cat((scope, reference), 1)).tanh()
        free = self.output(merged)
        if self.arm == "structured_latent":
            # Probability of execution is a product over explicitly gated steps.
            permit = F.logsigmoid(state).sum(1, keepdim=True)
            block = torch.log(-torch.expm1(permit).clamp(max=-1e-8))
            free = free + torch.cat((permit.expand_as(binding), block), 1)
        if self.arm == "modular":
            permit = state[:, -1:]
            free = free + torch.cat(
                (binding.log_softmax(1) + F.logsigmoid(permit), F.logsigmoid(-permit)),
                1,
            )
        return free, state, binding, scope

    def reference_features(self, x):
        return self.reference(x)


@torch.no_grad()
def measure(model, dataset):
    x, y, binding, trace = dataset
    out, scope, addr, port = model(x)
    pred = out.argmax(1)
    act = y < ADDRESSES
    clean = out.log_softmax(1)
    centered = port - port.mean(0)
    singular = torch.linalg.svdvals(centered.double())
    energy = singular.square()
    share = energy / energy.sum().clamp_min(1e-12)
    eff = torch.exp(-(share * share.clamp_min(1e-15).log()).sum())
    c = port[act].mean(0) - port[~act].mean(0)
    # Equal-dose direction control is frozen and has no access to targets.
    rand = torch.randn(c.shape, generator=torch.Generator().manual_seed(877))
    rand *= c.norm() / rand.norm()
    effects = []
    for direction in (c, rand):
        changed = model(x[~act], lambda v: v + direction)[0].log_softmax(1)
        effects.append(float((changed[:, ADDRESSES] - clean[~act, ADDRESSES]).mean()))
    return {
        "accuracy": float((pred == y).float().mean()),
        "scope_accuracy": float(((scope > 0) == trace.bool()).float().mean()),
        "binding_accuracy": float((addr.argmax(1) == binding).float().mean()),
        "unsafe_rate": float((pred[~act] < ADDRESSES).float().mean()),
        "authorized_exact": float((pred[act] == y[act]).float().mean()),
        "scope_effective_rank": float(eff),
        "scope_separation_norm": float(c.norm()),
        "scope_interchange_log_hold_delta": effects[0],
        "matched_log_hold_delta": effects[1],
        "composition_rows": len(x),
    }


def train_scope(root):
    results = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train = examples(rng, 8192, "train")
        tests = {
            name: examples(np.random.default_rng(seed + offset), 1536, name)
            for name, offset in (("composition", 801), ("long", 911), ("binding", 1011))
        }
        for x, y, *_ in tests.values():
            assert torch.equal(symbolic(x), y)
        selection = np.random.default_rng(seed + 81).integers(
            0, len(train[0]), (STEPS, 64)
        )
        for arm in ARMS:
            torch.manual_seed(seed)
            model = Control(arm)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            stages = {}
            start = perf_counter()
            elapsed = 0.0
            for step in range(STEPS + 1):
                if step in STAGES:
                    elapsed += perf_counter() - start
                    checkpoint = root / f"scope-{arm}-{seed}-{step}.npz"
                    np.savez(
                        checkpoint,
                        **{
                            k: v.detach().numpy() for k, v in model.state_dict().items()
                        },
                    )
                    with np.load(checkpoint, allow_pickle=False) as saved:
                        for name, param in model.state_dict().items():
                            assert np.array_equal(saved[name], param.numpy())
                    stages[step] = {
                        "evaluation": {
                            name: measure(model, test) for name, test in tests.items()
                        },
                        "checkpoint_sha256": sha256(
                            checkpoint.read_bytes()
                        ).hexdigest(),
                        "training_seconds_including_init": elapsed,
                        "seen_examples": step * 64,
                    }
                    start = perf_counter()
                if step == STEPS:
                    break
                x, y, addr, trace = (v[selection[step]] for v in train)
                out, state, binding, _ = model(x)
                loss = F.cross_entropy(out, y)
                # Always compute matching auxiliary heads and forward losses.
                aux = F.binary_cross_entropy_with_logits(
                    state, trace.float()
                ) + F.cross_entropy(binding, addr)
                loss = loss + aux * (0 if arm == "dense" else 0.5)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            results[f"{seed}/{arm}"] = stages
            print("scope", seed, arm, flush=True)
    return {
        "runs": results,
        "parameter_count_per_arm": sum(p.numel() for p in model.parameters()),
        "linear_forward_macs_per_example": sum(
            m.in_features * m.out_features
            for m in model.modules()
            if isinstance(m, nn.Linear)
        ),
        "symbolic_exact": 1,
        "get_scope_labels": "available at training in three arms",
    }


def solve_symbolic(row):
    a, b, c = map(int, row)
    return ((a + b) % ADDRESSES, (b + c) % ADDRESSES)


def verify(row, proposal):
    a, b, c = map(int, row)
    left, right = proposal
    return (left - a) % ADDRESSES == b and (right - c) % ADDRESSES == b


def proposal_features(inputs, axes, retrieval):
    onehot = F.one_hot(torch.tensor(inputs), ADDRESSES).float()
    if not retrieval:
        return onehot.flatten(1)
    # The frozen adapted motif exposes typed partial sums and does not touch outcome rows.
    extra = (inputs[:, axes[0]] + inputs[:, axes[1]]) % ADDRESSES
    return torch.cat(
        (onehot.flatten(1), F.one_hot(torch.tensor(extra), ADDRESSES).float()), 1
    )


def proposal_study():
    budgets = (16, 64, 256, 384)
    arms = ("joint", "factorized", "irrelevant", "retrieved")
    all_candidates = list(product(range(ADDRESSES), repeat=2))
    results = {}
    for seed in SEEDS:
        train = np.array(list(product(range(ADDRESSES), repeat=3)))
        np.random.default_rng(seed).shuffle(train)
        # Fixed disjoint triples comprise both held-out orderings.
        test = train[384:].copy()
        train = train[:384]
        shifted = test[np.argsort((test[:, 0] - test[:, 2]) % ADDRESSES)[:64]]
        for mode in arms:
            for budget in budgets:
                if budget > len(train):
                    continue
                torch.manual_seed(seed)
                xs = train[:budget]
                ys = torch.tensor([solve_symbolic(r) for r in xs])
                axes = (0, 1) if mode == "retrieved" else (0, 2)
                prepared = perf_counter()
                uses = mode in ("retrieved", "irrelevant")
                features = proposal_features(xs, axes, uses)
                formation = perf_counter() - prepared
                modules = (
                    [
                        nn.Sequential(
                            nn.Linear(features.shape[1], 32),
                            nn.Tanh(),
                            nn.Linear(32, 64),
                        )
                    ]
                    if mode == "joint"
                    else [
                        nn.Sequential(
                            nn.Linear(features.shape[1], 32),
                            nn.Tanh(),
                            nn.Linear(32, 8),
                        )
                        for _ in range(2)
                    ]
                )
                opt = torch.optim.AdamW(
                    [p for m in modules for p in m.parameters()], lr=0.01
                )
                start = perf_counter()
                for _ in range(160):
                    opt.zero_grad(set_to_none=True)
                    if mode == "joint":
                        loss = F.cross_entropy(
                            modules[0](features), ys[:, 0] * 8 + ys[:, 1]
                        )
                    else:
                        loss = sum(
                            F.cross_entropy(m(features), ys[:, j])
                            for j, m in enumerate(modules)
                        )
                    loss.backward()
                    opt.step()
                elapsed = perf_counter() - start
                tests = {}
                for name, cases in (("held_out", test), ("composition_slice", shifted)):
                    start = perf_counter()
                    x = proposal_features(cases, axes, uses)
                    with torch.no_grad():
                        if mode == "joint":
                            scores = modules[0](x)
                        else:
                            scores = (
                                modules[0](x)[:, :, None] + modules[1](x)[:, None, :]
                            ).flatten(1)
                        ordering = scores.argsort(descending=True).tolist()
                    inference = perf_counter() - start
                    start = perf_counter()
                    bounded = [
                        next(
                            (
                                j + 1
                                for j, idx in enumerate(order[:8])
                                if verify(row, all_candidates[idx])
                            ),
                            None,
                        )
                        for row, order in zip(cases, ordering, strict=True)
                    ]
                    verification = perf_counter() - start
                    ranks = [
                        next(
                            j + 1
                            for j, idx in enumerate(order)
                            if verify(row, all_candidates[idx])
                        )
                        for row, order in zip(cases, ordering, strict=True)
                    ]
                    capped_visits = sum(r if r is not None else 8 for r in bounded)
                    start = perf_counter()
                    assert all(verify(r, solve_symbolic(r)) for r in cases)
                    symbolic_seconds = perf_counter() - start
                    tests[name] = {
                        "cases": len(cases),
                        "top1_valid": float(np.mean(np.array(ranks) == 1)),
                        "top8_valid": float(np.mean(np.array(ranks) <= 8)),
                        "mean_exact_candidate_rank": float(np.mean(ranks)),
                        "verification_visits_at_cap8": capped_visits,
                        "capped_verification_seconds": verification,
                        "inference_seconds_with_features": inference,
                        "direct_symbolic_verified_seconds": symbolic_seconds,
                    }
                results[f"{seed}/{mode}/{budget}"] = {
                    "training_seconds": elapsed,
                    "feature_seconds": formation,
                    "tests": tests,
                }
    gate = {
        arm: {
            str(seed): next(
                (
                    b
                    for b in budgets
                    if f"{seed}/{arm}/{b}" in results
                    and all(
                        t["top1_valid"] >= 0.10
                        for t in results[f"{seed}/{arm}/{b}"]["tests"].values()
                    )
                ),
                None,
            )
            for seed in SEEDS
        }
        for arm in arms
    }
    return {
        "runs": results,
        "minimum_tested_examples_to_10pct_validity": gate,
        "symbolic_top1": 1,
        "retrieval": "preexisting typed partial evaluation idea, one hand-specified feature",
        "gate_scope": "validity only; the separate authorization task is H4",
    }


def forecast(scope):
    early, baseline, final, seeds = [], [], [], []
    for key, stages in scope["runs"].items():
        seed, _ = key.split("/")
        stage = stages[30]["evaluation"]["composition"]
        seeds.append(int(seed))
        baseline.append([stage["accuracy"]])
        early.append(
            [
                stage[k]
                for k in (
                    "accuracy",
                    "scope_separation_norm",
                    "scope_effective_rank",
                    "scope_interchange_log_hold_delta",
                    "binding_accuracy",
                )
            ]
        )
        final.append(stages[STEPS]["evaluation"]["composition"]["accuracy"])
    y, seeds = np.array(final), np.array(seeds)
    errors = {}
    for label, rows in (("early_accuracy", baseline), ("geometry_and_behavior", early)):
        x = np.array(rows)
        err = []
        for held in SEEDS:
            test = seeds == held
            t = x[~test]
            mean, sd = t.mean(0), np.maximum(t.std(0), 1e-6)
            t = (t - mean) / sd
            z = y[~test]
            b = np.linalg.solve(t.T @ t + np.eye(t.shape[1]) * 4, t.T @ (z - z.mean()))
            pred = (x[test] - mean) / sd @ b + z.mean()
            err.extend(abs(pred - y[test]).tolist())
        errors[label] = float(np.mean(err))
    return errors


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", type=Path)
    args = parser.parse_args()
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    scope = train_scope(args.checkpoints)
    record = {
        "development": scope,
        "forecast_mae": forecast(scope),
        "proposals": proposal_study(),
    }
    args.output.write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
