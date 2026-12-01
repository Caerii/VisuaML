"""Compare learned and symbolic selection of probes and exact shortcuts."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import erf, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from evaluate_discovered_dynamics import (
    MODULUS as P, certify, dense_index, dense_jump, freeze, rook, shrikhande,
    solve_unique, tensor_jump,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "adaptive-abstractions"
ACTIONS = ("labels", "contrast", "witness", "diagonal", "routing", "recurrence")
BUDGET = 12
MAX_ORDER = 5
HORIZONS = (0, 1, 257, 1_000_000_000_039)


@dataclass(frozen=True)
class Shortcut:
    kind: str
    data: tuple[int, ...]


class Session:
    """An opaque transition oracle and exact certifier, shared by all policies."""

    def __init__(self, matrix, seed):
        self._matrix = matrix
        self.size = len(matrix)
        self.labels = np.arange(1, self.size+1, dtype=np.int64)
        contrast = np.random.default_rng(seed).integers(1, P, size=self.size, dtype=np.int64)
        self.paths = [[self.labels], [contrast], []]
        self.witness = None
        self.attempted = set()
        self.trace = []
        self.probes = self.certificates = self.matrix_products = 0

    def _fit(self, which):
        rows = self.paths[which]
        for order in range(1, min(MAX_ORDER, len(rows)-1)+1):
            candidate = solve_unique(rows[:order], rows[order])
            if candidate is None:
                continue
            weights = np.asarray(candidate, dtype=np.int64)
            if all(np.array_equal(weights @ np.stack(rows[j-order:j]) % P, rows[j])
                   for j in range(order+1, len(rows))):
                item = Shortcut("recurrence", candidate)
                yield (len(rows)-order-1, item)

    def options(self):
        proposals = {}
        if len(self.paths[0]) > 1:
            observed = self.paths[0][1]
            inv = np.array([pow(int(x), -1, P) for x in self.labels], dtype=np.int64)
            diagonal = Shortcut("diagonal", tuple(map(int, observed*inv % P)))
            if diagonal not in self.attempted:
                proposals[3] = diagonal
            if np.array_equal(np.sort(observed), self.labels):
                routing = Shortcut("routing", tuple(map(int, observed-1)))
                if routing not in self.attempted:
                    proposals[4] = routing
        fits = [list(self._fit(which)) for which in range(3)]
        recurrences = [fit for path in fits for fit in path if fit[1] not in self.attempted]
        if recurrences:
            _, proposals[5] = max(recurrences, key=lambda fit: (fit[0], -len(fit[1].data)))
        # An exact linear dependence persists on this trajectory. Further
        # probes on it cannot expose a different mode of the same operator.
        enabled = [len(path) <= MAX_ORDER+1 and not fit for path, fit in zip(self.paths, fits, strict=True)]
        enabled[2] = self.witness is not None or (enabled[2] and bool(self.paths[2]))
        return proposals, tuple(enabled + [i in proposals for i in range(3, 6)])

    def features(self, proposals, enabled):
        features = [*map(float, enabled)]
        for path in self.paths:
            height = max(0, len(path)-1)
            features.extend((height/(MAX_ORDER+1), float(height > 0 and np.array_equal(path[-1], path[-2]))))
        features.extend((self.size/64, self.probes/BUDGET, self.certificates/BUDGET,
                         float(self.witness is not None), len(proposals[5].data)/MAX_ORDER if 5 in proposals else 0.))
        recent = self.trace[-1]["action"] if self.trace else ""
        features.extend(float(recent == label) for label in ACTIONS)
        if len(self.paths[0]) > 1:
            observed = self.paths[0][1]
            features.extend((np.mean(observed == self.labels), len(np.unique(observed))/self.size))
        else:
            features.extend((0., 0.))
        return features

    def verify(self, item):
        if item.kind == "recurrence":
            return certify(self._matrix, item.data)
        if item.kind == "diagonal":
            expected = np.diag(item.data)
        else:
            expected = np.eye(self.size, dtype=np.int64)[list(item.data)]
        diff = np.argwhere(self._matrix != expected)
        if not len(diff):
            return {"accepted": True, "basis_vectors": self.size, "matrix_products": 0}
        row, column = map(int, diff[0])
        return {"accepted": False, "basis_input": column, "different_coordinate": row,
                "matrix_products": 0}

    def act(self, action, proposals):
        event = {"action": ACTIONS[action]}
        self.trace.append(event)
        if action < 3:
            path = self.paths[action]
            if action == 2 and self.witness is not None:
                path[:] = [np.eye(self.size, dtype=np.int64)[self.witness]]
                event["basis_input"] = self.witness
                self.witness = None
            path.append(self._matrix @ path[-1] % P)
            self.probes += 1
            return None
        item = proposals[action]
        self.attempted.add(item)
        check = self.verify(item)
        self.certificates += 1
        self.matrix_products += len(item.data)-1 if item.kind == "recurrence" else 0
        event.update({"kind": item.kind, "parameters": list(item.data), "certificate": check})
        if check["accepted"]:
            return item
        self.witness = check["basis_input"]
        return None


def symbolic(session, proposals, enabled):
    """Evidence-guided search. All decision inputs are visible probe records."""
    if 4 in proposals:
        return 4
    if 3 in proposals and len(session.paths[0]) == 2:
        return 3
    if 5 in proposals and (len(session.paths[0]) >= 4 or len(proposals[5].data) >= 2):
        return 5
    if enabled[2] and session.witness is not None:
        return 2
    if 5 in proposals:
        return 5
    return max((i for i in range(3) if enabled[i]), key=lambda i: len(session.paths[i]),
               default=next(i for i, active in enumerate(enabled) if active))


class Policy(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.input = nn.Linear(features, 32)
        self.position = nn.Embedding(BUDGET, 32)
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm = nn.LayerNorm(32)
        self.output = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, len(ACTIONS)))

    def forward(self, history):
        steps = history.shape[1]
        embedding = self.input(history) + self.position(torch.arange(steps, device=history.device))
        future = torch.ones((steps, steps), device=history.device, dtype=torch.bool).triu(1)
        read, _ = self.attention(embedding, embedding, embedding, attn_mask=future, need_weights=False)
        return self.output(self.norm(embedding + read))

    @torch.jit.export
    def cache_weights(self):
        return (self.input.weight, self.input.bias, self.position.weight,
                self.attention.in_proj_weight, self.attention.in_proj_bias,
                self.attention.out_proj.weight, self.attention.out_proj.bias,
                self.norm.weight, self.norm.bias, self.output[0].weight, self.output[0].bias,
                self.output[2].weight, self.output[2].bias)


class CachedPolicy:
    """Same learned transformer with preallocated causal keys and values."""

    def __init__(self, weights):
        self.weights = weights
        self.keys = np.empty((4, BUDGET, 8), dtype=np.float32)
        self.values = np.empty_like(self.keys)
        self.steps = 0

    def step(self, features):
        w, b, positions, qkv_w, qkv_b, out_w, out_b, scale, bias, hidden_w, hidden_b, action_w, action_b = self.weights
        index = self.steps
        x = w @ np.asarray(features, dtype=np.float32) + b + positions[index]
        query, key, value = (qkv_w @ x + qkv_b).reshape(3, 4, 8)
        self.keys[:, index] = key
        self.values[:, index] = value
        self.steps += 1
        score = (self.keys[:, :self.steps] @ query[:, :, None]).squeeze(2) / sqrt(8)
        weights = np.exp(score - score.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        read = (weights[:, None, :] @ self.values[:, :self.steps]).reshape(-1)
        x = x + (out_w @ read + out_b)
        centered = x - x.mean()
        normalized = centered / np.sqrt(np.mean(centered*centered) + 1e-5) * scale + bias
        hidden = hidden_w @ normalized + hidden_b
        gate = np.fromiter((.5*(1+erf(float(item)/sqrt(2))) for item in hidden), dtype=np.float32)
        return action_w @ (hidden*gate) + action_b


def training_matrix(kind, n, rng, masked):
    roots = rng.choice(np.arange(1, 24), size=4, replace=False).astype(np.int64)
    if kind == 0:
        return np.diag(rng.integers(1, 23, size=n, dtype=np.int64))
    if kind == 1:
        return np.eye(n, dtype=np.int64)[rng.permutation(n)]
    diag = np.resize(roots[:kind], n)
    a = np.diag(diag)
    for _ in range(n*3):
        i, j = map(int, rng.choice(np.arange(int(masked), n), size=2, replace=False))
        multiplier = int(rng.integers(1, 8))
        a[i] = (a[i]+multiplier*a[j]) % P
        a[:, j] = (a[:, j]-multiplier*a[:, i]) % P
    if masked:
        basis = np.eye(n, dtype=np.int64)
        inverse = basis.copy()
        basis[:, 0] = np.arange(1, n+1)
        inverse[1:, 0] = -basis[1:, 0]
        a = basis @ a @ inverse % P
    return a


def oracle_teacher(session, proposals, enabled):
    # Offline hindsight labels can inspect the training verifier. A trained
    # policy never receives these checks until it chooses to pay for them.
    correct = []
    for action, candidate in proposals.items():
        if session.verify(candidate)["accepted"]:
            work = len(candidate.data) if action == 5 else 0
            correct.append((work, action))
    if correct:
        return min(correct)[1]
    if session.witness is not None and enabled[2]:
        return 2
    return max((i for i in range(3) if enabled[i]), key=lambda i: (len(session.paths[i]), -i),
               default=next(i for i, active in enumerate(enabled) if active))


def train():
    rng = np.random.default_rng(331901)
    torch.manual_seed(7521)
    examples = []
    for task in range(175):
        matrix = training_matrix(task % 5, int(rng.integers(8, 15)), rng, task % 3 == 0)
        session = Session(matrix, task+100)
        session.act(0, {})
        tape, masks, labels = [], [], []
        for step in range(BUDGET):
            proposals, enabled = session.options()
            if not any(enabled):
                break
            tape.append(session.features(proposals, enabled))
            masks.append(enabled)
            action = oracle_teacher(session, proposals, enabled)
            labels.append(action)
            # Visit some recoverable wrong paths so the policy sees failed checks.
            if task % 4 == 0 and step == 0 and 3 in proposals:
                action = 3
            if session.act(action, proposals):
                break
        examples.append((tape, masks, labels))

    width = len(examples[0][0][0])
    x = torch.zeros(len(examples), BUDGET, width)
    choices = torch.ones(len(examples), BUDGET, len(ACTIONS), dtype=torch.bool)
    y = torch.full((len(examples), BUDGET), -100, dtype=torch.long)
    for index, (tape, masks, labels) in enumerate(examples):
        x[index, :len(tape)] = torch.tensor(tape)
        choices[index, :len(tape)] = torch.tensor(masks)
        y[index, :len(tape)] = torch.tensor(labels)
    policy = Policy(width)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=.003)
    for _ in range(26):
        for batch in torch.randperm(len(examples)).split(25):
            logits = policy(x[batch]).masked_fill(~choices[batch], -1e9)
            loss = F.cross_entropy(logits.flatten(0, 1), y[batch].flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    saved = BytesIO()
    frozen = torch.jit.freeze(torch.jit.script(policy.eval()), preserved_attrs=["cache_weights"])
    torch.jit.save(frozen, saved)
    artifact = saved.getvalue()
    return torch.jit.load(BytesIO(artifact)), artifact, int((y != -100).sum())


def heldouts():
    rng = np.random.default_rng(99071)
    cases = []
    for n in (19, 23, 29):
        diag = (np.arange(n)*7 % 31).astype(np.int64)
        cases.append((f"diagonal-{n}", np.diag(diag), True))
        route = (np.arange(n)*5+7) % n
        cases.append((f"affine-routing-{n}", np.eye(n, dtype=np.int64)[route], True))
    cases.extend([("rook", rook(4), True), ("shrikhande", shrikhande(), True)])
    for n, level in ((17, 3), (23, 4), (29, 5)):
        jordan = np.eye(n, dtype=np.int64)*11
        for slot in range(n-1):
            if (slot+1) % level:
                jordan[slot, slot+1] = int(rng.integers(1, P))
        order = rng.permutation(n)
        cases.append((f"repeated-mode-{level}", jordan[np.ix_(order, order)], True))
    for scale in (7, 13):
        trap = np.eye(21, dtype=np.int64)*scale
        trap[0, 1:3] = [3, P-2]  # The label probe [1, 2, 3, ...] hides this mode.
        cases.append((f"hidden-mode-{scale}", trap, True))
    for n in (18, 24):
        cases.append((f"unstructured-{n}", rng.integers(0, P, size=(n, n), dtype=np.int64), False))
    return cases


def execute(matrix, item, starts, horizons, module):
    order = len(item.data)
    index = dense_index(matrix, max(horizons))
    for x in starts:
        for h in horizons:
            if item.kind == "recurrence":
                actual = tensor_jump(module, matrix, x, h, order)
            elif item.kind == "diagonal":
                actual = x * np.array([pow(v, h, P) for v in item.data], dtype=np.int64) % P
            else:
                route = np.asarray(item.data)
                actual = x
                exponent = h
                while exponent:
                    if exponent % 2:
                        actual = actual[route]
                    route = route[route]
                    exponent //= 2
            assert np.array_equal(actual, dense_jump(index, x, h))


def discover(matrix, seed, arm, policy, weights):
    session = Session(matrix, seed)
    session.act(0, {})
    tape = []
    start = perf_counter_ns()
    policy_ns = 0
    result = None
    cache = CachedPolicy(weights) if arm == "cached_transformer" else None
    for _ in range(BUDGET):
        proposals, enabled = session.options()
        if not any(enabled):
            break
        began = perf_counter_ns()
        if arm == "symbolic":
            action = symbolic(session, proposals, enabled)
        elif cache is not None:
            logits = cache.step(session.features(proposals, enabled))
            action = int(np.where(enabled, logits, -np.inf).argmax())
        else:
            tape.append(session.features(proposals, enabled))
            context = tape if arm == "transformer" else tape[-1:]
            logits = policy(torch.tensor([context], dtype=torch.float32))[0, -1]
            action = int(logits.masked_fill(~torch.tensor(enabled), -1e9).argmax())
        policy_ns += perf_counter_ns()-began
        result = session.act(action, proposals)
        if result:
            break
    elapsed = perf_counter_ns()-start
    return result, {"probes": session.probes, "certificates": session.certificates, "certificate_matrix_products": session.matrix_products,
                    "policy_ns": policy_ns, "discovery_ns": elapsed, "trace": session.trace}


def audit_cache(matrix, seed, policy, weights, trace):
    session = Session(matrix, seed)
    session.act(0, {})
    cache = CachedPolicy(weights)
    tape = []
    for move in trace[1:]:
        proposals, enabled = session.options()
        features = session.features(proposals, enabled)
        tape.append(features)
        full = policy(torch.tensor([tape], dtype=torch.float32))[0, -1].numpy()
        incremental = cache.step(features)
        assert np.allclose(full, incremental, atol=2e-5, rtol=2e-5)
        action = ACTIONS.index(move["action"])
        assert action == int(np.where(enabled, incremental, -np.inf).argmax())
        session.act(action, proposals)
    return len(tape)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--policy", type=Path, help="Replay a previously frozen policy instead of training")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    began = perf_counter_ns()
    if opts.policy:
        artifact = opts.policy.read_bytes()
        policy, training_decisions = torch.jit.load(BytesIO(artifact)), None
    else:
        policy, artifact, training_decisions = train()
    preparation_ns = perf_counter_ns()-began
    # Entire operators for evaluation are created only after serialization.
    cases = heldouts()
    records = []
    weights = tuple(value.detach().numpy() for value in policy.cache_weights())
    arms = ("symbolic", "transformer", "cached_transformer", "last_observation")
    totals = {arm: Counter() for arm in arms}
    audited_decisions = 0
    with torch.inference_mode():
        for index, (name, matrix, supported) in enumerate(cases):
            record = {"system": name, "states": len(matrix), "in_grammar": supported, "arms": {}}
            starts = np.random.default_rng(844+index).integers(0, P, size=(3, len(matrix)))
            offset = index % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                result, run = discover(matrix, 9160+index, arm, policy, weights)
                info = totals[arm]
                info["probes"] += run["probes"]
                info["certificates"] += run["certificates"]
                info["certificate_matrix_products"] += run["certificate_matrix_products"]
                if result:
                    assert supported, (name, result)
                    module = freeze(result.data)[0] if result.kind == "recurrence" else None
                    execute(matrix, result, starts, HORIZONS, module)
                    run["verified_queries"] = len(starts)*len(HORIZONS)
                    info["solved"] += 1
                    info["verified_queries"] += run["verified_queries"]
                    if result.kind == "recurrence":
                        # Reuse unchanged coefficients on a differently indexed operator.
                        permutation = np.random.default_rng(6611+index).permutation(len(matrix))
                        transfer = shrikhande() if name == "rook" else matrix[np.ix_(permutation, permutation)]
                        assert certify(transfer, result.data)["accepted"]
                        execute(transfer, result, starts, HORIZONS, module)
                        run["transfer_queries"] = len(starts)*len(HORIZONS)
                        info["transferred_queries"] += run["transfer_queries"]
                elif not supported:
                    info["abstained_outside_grammar"] += 1
                run["chosen"] = result.kind if result else None
                record["arms"][arm] = run
            trace = record["arms"]["transformer"]["trace"]
            assert record["arms"]["cached_transformer"]["trace"] == trace
            audited_decisions += audit_cache(matrix, 9160+index, policy, weights, trace)
            records.append(record)
    for arm in arms:
        totals[arm]["median_discovery_ns"] = median(case["arms"][arm]["discovery_ns"] for case in records)
        totals[arm]["median_policy_ns"] = median(case["arms"][arm]["policy_ns"] for case in records)
        totals[arm]["certified_by_total_actions"] = {
            cap: sum(case["arms"][arm]["chosen"] is not None and len(case["arms"][arm]["trace"]) <= cap
                     for case in records)
            for cap in (2, 4, 6, 8, BUDGET+1)
        }
    receipt = {"training_decisions": training_decisions, "training_operators": 175, "policy_preparation_ns": preparation_ns,
               "cached_decisions_audited_against_full_logits": audited_decisions,
               "policy_sha256": sha256(artifact).hexdigest(), "budget_after_common_probe": BUDGET,
               "horizons": HORIZONS, "totals": totals, "cases": records}
    if opts.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "policy.pt").write_bytes(artifact)
        (OUT / "results.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
