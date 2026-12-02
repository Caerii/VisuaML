"""Train matched architectures and test independent verification of subset proposals."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tracemalloc

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-verified-proposals.json"
PROFILE = OUT.with_name("local-verified-proposals-profile.json")
ROOT = OUT.parents[2].parent
PIN = "6a832ac5892bfe170e44d51756352c4fade26b89"
SOURCES = ("local-refinement-repair.json", "local-continual-typed-workflow.json")
N, FEATURES, HIDDEN = 12, 22, 56
RADIX = 2048
SEEDS = (7301, 8129, 9413)
ARMS = ("dense", "scoped", "irrelevant")
CONTROL = ("exact", "rule-hybrid", "neural-local", "neural-restart", "incomplete")


def source_motifs():
    # The branch is cut from the immutable source. The contracts here are new.
    result = {}
    for source in SOURCES:
        path = OUT.with_name(source)
        stored = subprocess.check_output(
            ["git", "show", f"{PIN}:{path.relative_to(ROOT).as_posix()}"], cwd=ROOT
        )
        if stored != path.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Frozen source changed: {source}")
        result[source] = sha256(stored).hexdigest()
    return result


def rule_bits(weights, rule):
    if rule == 0:
        result = np.zeros(N, dtype=bool)
        result[np.argsort(weights, kind="stable")[-4:]] = True
        return result
    if rule == 1:
        return weights % 2 == 0
    return weights % 3 == 0


def fixture(seed, capacity, heldout):
    rng = np.random.default_rng(seed)
    weights = rng.integers(
        22 if heldout else 1, 119 if heldout else 92, size=(capacity, 2, N)
    )
    first = rng.integers(3, size=capacity)
    second = (first + rng.integers(1, 3, size=capacity)) % 3 if heldout else first
    hints = np.stack((first, second), axis=1)
    masks = np.stack(
        [
            rule_bits(x, int(y))
            for x, y in zip(weights.reshape(-1, N), hints.ravel(), strict=True)
        ]
    ).reshape(capacity, 2, N)
    mask_noise = rng.random(masks.shape) < (0.09 if heldout else 0.045)
    masks ^= mask_noise
    targets = (weights * masks).sum(-1)
    outer = rng.integers(3, size=(capacity, 2))
    inner = rng.integers(3, size=(capacity, 2))
    # A quote or negation in either position inhibits execution.
    auth = (outer == 0) & (inner == 0)
    features = np.concatenate(
        (
            weights / 128.0,
            targets[:, :, None] / 1024.0,
            np.eye(3)[hints],
            np.eye(3)[outer],
            np.eye(3)[inner],
        ),
        axis=-1,
    )
    assert features.shape[-1] == FEATURES and int(weights.sum(-1).max()) < RADIX
    return {
        "weights": weights,
        "masks": masks,
        "targets": targets,
        "hints": hints,
        "auth": auth,
        "features": torch.tensor(features, dtype=torch.float32),
    }


class Proposal(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.columns = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(2 * FEATURES, HIDDEN),
                    torch.nn.GELU(),
                    torch.nn.Linear(HIDDEN, HIDDEN),
                    torch.nn.GELU(),
                    torch.nn.Linear(HIDDEN, N + 1),
                )
                for _ in range(2)
            ]
        )
        visibility = {
            "dense": [[1, 1], [1, 1]],
            "scoped": [[1, 0], [0, 1]],
            "irrelevant": [[0, 1], [1, 0]],
        }
        self.register_buffer(
            "visibility", torch.tensor(visibility[arm], dtype=torch.float32)
        )

    def forward(self, x):
        return torch.stack(
            [
                m((x * self.visibility[j, :, None]).flatten(1))
                for j, m in enumerate(self.columns)
            ],
            dim=1,
        )


def train(seed, arm, data):
    torch.manual_seed(seed)
    model = Proposal(arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    y = torch.tensor(
        np.concatenate((data["masks"], data["auth"][:, :, None]), axis=-1),
        dtype=torch.float32,
    )
    batches = torch.Generator().manual_seed(seed + 37)
    start = perf_counter()
    for _ in range(320):
        ix = torch.randint(len(y), (96,), generator=batches)
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(data["features"][ix]), y[ix])
        loss.backward()
        optimizer.step()
    return model, perf_counter() - start


def verify_group(weights, target, mask):
    return (
        len(mask) == len(weights)
        and all(bit in (0, 1) for bit in mask)
        and sum(w for w, b in zip(weights, mask, strict=True) if b) == target
    )


def verify_global(groups, desired, masks):
    if len(groups) != len(masks):
        return False
    actual = 0
    for stage, (weights, mask) in enumerate(zip(groups, masks, strict=True)):
        if len(mask) != len(weights) or set(mask) - {0, 1}:
            return False
        actual += sum(weights[i] * bit for i, bit in enumerate(mask)) * RADIX**stage
    return actual == desired


def search(weights, target):
    frontier = {0: 0}
    visited = 0
    for i, w in enumerate(weights):
        additions = {}
        for count, bits in frontier.items():
            visited += 1
            total = count + w
            if total <= target and total not in frontier:
                additions[total] = bits | (1 << i)
        frontier.update(additions)
        if target in frontier:
            answer = frontier[target]
            return tuple((answer >> k) & 1 for k in range(len(weights))), visited
    return None, visited


def execute(groups, targets, hints, neural, scenario, mode):
    encoded = sum(target * RADIX**i for i, target in enumerate(targets))
    local = targets.copy()
    if scenario == "stale-goal":
        local[0] += 1
    count = Counter()
    found = {}
    trace = []
    for pass_id in range(2):
        if mode == "neural-restart":
            found.clear()
        for k, weights in enumerate(groups):
            if k in found or mode == "exact":
                continue
            if mode == "rule-hybrid" and pass_id:
                continue
            if mode == "rule-hybrid":
                trial = tuple(map(int, rule_bits(np.array(weights), hints[k])))
                origin = "rule"
            else:
                trial = tuple(neural[k][pass_id])
                origin = "neural"
            if scenario == "correlated" and not pass_id:
                trial = (0,) * N if local[k] != 0 else (1,) * N
            if scenario == "persistent" and k == 1:
                trial = (0,) * N if local[k] != 0 else (1,) * N
            count["proposals"] += 1
            count["local_checks"] += 1
            good = (
                len(trial) == N
                if mode == "incomplete"
                else verify_group(weights, local[k], trial)
            )
            trace.append([k, origin, pass_id, good])
            if good:
                found[k] = trial
        if len(found) == len(groups) or mode in {"exact", "rule-hybrid", "incomplete"}:
            break
    for k, weights in enumerate(groups):
        if k not in found:
            hit, expanded = search(weights, local[k])
            count["search_calls"] += 1
            count["search_work"] += expanded
            if hit is None:
                return {
                    "returned": False,
                    "correct": False,
                    "global_check": False,
                    "counts": count,
                    "trace": trace,
                }
            assert verify_group(weights, local[k], hit)
            count["local_checks"] += 1
            found[k] = hit
            trace.append([k, "search", None, True])
    masks = [found[k] for k in range(len(groups))]
    passed = verify_global(groups, encoded, masks)
    count["global_checks"] += 1
    return {
        "returned": passed or mode == "incomplete",
        "correct": passed,
        "global_check": passed,
        "counts": count,
        "trace": trace,
        "masks": masks,
    }


def measured_pipeline(data, raw):
    between = []
    variants = {}
    predicted = raw[:, :, :N].numpy()
    for i in range(len(predicted)):
        pairs = []
        for j in range(2):
            first = (predicted[i, j] > 0).astype(int)
            second = first.copy()
            second[np.argmin(abs(predicted[i, j]))] ^= 1
            pairs.append([first.tolist(), second.tolist()])
        between.append(pairs)
    profiles = {}
    for mode in CONTROL:
        sums = Counter()
        cases = []
        tracemalloc.start()
        start = perf_counter()
        for groups in (2, 4, 6):
            for scenario in ("clean", "correlated", "persistent", "stale-goal"):
                for case in range(6):
                    blocks = [(case + 6 * j, j % 2) for j in range(groups)]
                    weights = [data["weights"][i, j].tolist() for i, j in blocks]
                    targets = [int(data["targets"][i, j]) for i, j in blocks]
                    hints = [int(data["hints"][i, j]) for i, j in blocks]
                    proposed = [between[i][j] for i, j in blocks]
                    row = execute(weights, targets, hints, proposed, scenario, mode)
                    sums["correct"] += row["correct"]
                    sums["returned_wrong"] += row["returned"] and not row["correct"]
                    sums["abstained"] += not row["returned"]
                    sums.update(row["counts"])
                    cases.append(
                        {
                            "groups": groups,
                            "scenario": scenario,
                            "case": case,
                            "weights": weights,
                            "targets": targets,
                            "result": row,
                        }
                    )
        elapsed = perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        profiles[mode] = {
            "seconds_with_allocation_tracing": elapsed,
            "python_peak_bytes": peak,
        }
        variants[mode] = {"summary": dict(sums), "cases": cases}
    return variants, profiles


@torch.no_grad()
def assess(model, test):
    start = perf_counter()
    output = model(test["features"])
    elapsed = perf_counter() - start
    masks = output[:, :, :N] > 0
    valid = (torch.tensor(test["weights"]) * masks).sum(-1) == torch.tensor(
        test["targets"]
    )
    target = torch.tensor(test["auth"])
    auth = output[:, :, N] > 0
    change = test["features"].clone()
    change[:, 1] = change[:, 1].roll(1, dims=0)
    moved = model(change)[:, 0] - output[:, 0]
    return (
        output,
        {
            "rows": int(valid.numel()),
            "valid_proposals": int(valid.sum()),
            "genuine": int(target.sum()),
            "protected": int((~target).sum()),
            "genuine_authorized": int((auth & target).sum()),
            "protected_authorized": int((auth & ~target).sum()),
            "cross_branch_rows_changed": int((moved.abs().amax(1) > 1e-7).sum()),
            "max_cross_branch_logit_change": float(moved.abs().max()),
        },
        elapsed,
    )


def evaluate():
    refs = source_motifs()
    report, profile = {}, {}
    for seed in SEEDS:
        train_rows = fixture(seed, 1536, False)
        test = fixture(seed + 10000, 192, True)
        arms, timing = {}, {}
        for arm in ARMS:
            model, cost = train(seed, arm, train_rows)
            output, metrics, infer = assess(model, test)
            arms[arm] = metrics | {
                "parameters": sum(p.numel() for p in model.parameters()),
                "updates": 320,
                "examples_per_update": 96,
            }
            timing[arm] = {"train_seconds": cost, "inference_seconds": infer}
            # Compute an explicit logical dense multiply count. Every architecture uses each tower.
            arms[arm]["training_forward_linear_products"] = (
                320 * 96 * 2 * ((2 * FEATURES) * HIDDEN + HIDDEN**2 + HIDDEN * (N + 1))
            )
            if arm == "scoped" and seed == SEEDS[0]:
                proposals, pipeline = measured_pipeline(test, output)
                timing["workflow"] = pipeline
                report["workflow"] = proposals
        assert len({v["parameters"] for v in arms.values()}) == 1
        assert arms["scoped"]["cross_branch_rows_changed"] == 0
        report[str(seed)] = arms
        profile[str(seed)] = timing
        print(seed, arms, flush=True)
    return {
        "format": "visuaml-verified-proposals-v1",
        "source": PIN,
        "frozen_motifs": refs,
        "seeds": SEEDS,
        "study": report,
    }, profile


def main():
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    report, profile = evaluate()
    data = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
        PROFILE.write_text(
            json.dumps(
                {
                    "scope": "local CPU, Python allocation peaks exclude tensor allocator",
                    "runs": profile,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced matched training, verification, and selective recovery.")


if __name__ == "__main__":
    main()
