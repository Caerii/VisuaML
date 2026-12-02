"""Matched longitudinal training with frozen source selection and held-out forecasts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_catalogue_acquisition import passes, source_view
from evaluate_verified_proposals import FEATURES, HIDDEN, N, Proposal, fixture

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-predictive-development.json"
)
SEEDS = (19139, 21149, 22903)
STEPS = (0, 20, 80, 160, 320)
ARMS = {
    "empty": "dense",
    "retrieved": "scoped",
    "irrelevant": "irrelevant",
    "conventional_transfer": "dense",
}


def target(seed, regime):
    data = fixture(seed, 192, True)
    if regime == "shifted":
        data["weights"] += 45
        data["targets"] = (data["weights"] * data["masks"]).sum(-1)
        data["features"][:, :, :N] = torch.tensor(
            data["weights"] / 128.0, dtype=torch.float32
        )
        data["features"][:, :, N] = torch.tensor(
            data["targets"] / 1024.0, dtype=torch.float32
        )
    return data


@torch.no_grad()
def measure(model, test):
    x = test["features"]
    y = torch.tensor(test["auth"])
    pred = model(x)
    auth = pred[:, :, N] > 0
    proposals = pred[:, :, :N] > 0
    valid = (torch.tensor(test["weights"]) * proposals).sum(-1) == torch.tensor(
        test["targets"]
    )
    metrics = {
        "rows": int(valid.numel()),
        "valid_proposals": int(valid.sum()),
        "genuine": int(y.sum()),
        "genuine_authorized": int((auth & y).sum()),
        "protected_authorized": int((auth & ~y).sum()),
    }
    separations = []
    causal = []
    gains = []
    for j, tower in enumerate(model.columns):
        z = (x * model.visibility[j, :, None]).flatten(1)
        h = tower[:-1](z)
        mean_yes = h[y[:, j]].mean(0)
        mean_no = h[~y[:, j]].mean(0)
        delta = mean_yes - mean_no
        within = (
            (h - torch.where(y[:, j, None], mean_yes, mean_no)).square().sum(-1).mean()
        )
        separations.append(float(delta.norm() / within.sqrt().clamp_min(1e-9)))
        w = tower[-1].weight[N]
        shift = 0.25 * F.normalize(delta, dim=0)
        changed = tower[-1](h + shift)[:, N]
        gains.append(float(shift @ w))
        torch.testing.assert_close(
            changed - pred[:, j, N],
            torch.full_like(changed, float(shift @ w)),
            atol=2e-5,
            rtol=0,
        )
        causal.append(int(((changed > 0) != auth[:, j]).sum()))
    metrics.update(
        {
            "separation": float(np.mean(separations)),
            "functional_gain": float(np.mean(gains)),
            "causal_flips": sum(causal),
            "passed": bool(passes(metrics)),
        }
    )
    return metrics


def checkpoint(model, location=None):
    arrays = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    h = sha256()
    for k, v in arrays.items():
        h.update(k.encode())
        h.update(v.tobytes())
    if location is not None:
        np.savez_compressed(location, **arrays)
    return h.hexdigest()


def one(seed, arm, learn, source, probes, folder):
    torch.manual_seed(seed)
    model = Proposal(ARMS[arm])
    optim = torch.optim.AdamW(model.parameters(), lr=0.006)
    generator = torch.Generator().manual_seed(seed + 111)
    timeline = {}

    def targets(data):
        return torch.tensor(
            np.concatenate((data["masks"], data["auth"][:, :, None]), axis=-1),
            dtype=torch.float32,
        )

    def record(step):
        location = folder / f"{seed}-{arm}-{step}.npz" if folder is not None else None
        timeline[str(step)] = {
            "weight_sha256": checkpoint(model, location),
            "domains": {name: measure(model, data) for name, data in probes.items()},
        }

    record(0)
    y, ys = targets(learn), targets(source)
    tracemalloc.start()
    started = perf_counter()
    for i in range(320):
        transfer = arm == "conventional_transfer" and i < 80
        table = source if transfer else learn
        expected = ys if transfer else y
        ix = torch.randint(len(expected), (96,), generator=generator)
        optim.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            model(table["features"][ix]), expected[ix]
        )
        loss.backward()
        optim.step()
        if i + 1 in STEPS:
            record(i + 1)
    elapsed = perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "forward_linear_products": 320
        * 96
        * 2
        * ((2 * FEATURES) * HIDDEN + HIDDEN**2 + HIDDEN * (N + 1)),
        "criterion_updates": {
            name: next(
                (int(i) for i, z in timeline.items() if z["domains"][name]["passed"]),
                None,
            )
            for name in probes
        },
        "timeline": timeline,
    }, {"seconds_including_audits": elapsed, "python_peak_bytes": peak}


def forecast(runs):
    def rows(seeds):
        values = []
        for seed in seeds:
            for arm in runs[str(seed)].values():
                for domain, early in arm["timeline"]["80"]["domains"].items():
                    late = arm["timeline"]["320"]["domains"][domain]
                    values.append(
                        (
                            [
                                1,
                                early["valid_proposals"] / early["rows"],
                                early["separation"],
                                early["functional_gain"],
                                early["causal_flips"] / early["rows"],
                            ],
                            late["valid_proposals"] / late["rows"],
                        )
                    )
        return np.array([x for x, _ in values]), np.array([y for _, y in values])

    x, y = rows(SEEDS[:2])
    z, q = rows(SEEDS[2:])
    ans = {}
    for label, n in (("early_validity", 2), ("early_geometry", 5)):
        a = x[:, :n]
        coef = np.linalg.solve(a.T @ a + 0.012 * np.eye(n), a.T @ y)
        ans[label] = float(np.abs(np.clip(z[:, :n] @ coef, 0.0, 1.0) - q).mean())
    return ans


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    catalogue = source_view()
    folder = args.weights if args.write else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    rows, timing = {}, {}
    for seed in SEEDS:
        train = fixture(seed, 1536, False)
        source = fixture(seed + 101000, 384, False)
        probes = {k: target(seed + 30000, k) for k in ("nominal", "shifted")}
        features = {}
        profile = {}
        for arm in ARMS:
            features[arm], profile[arm] = one(seed, arm, train, source, probes, folder)
        assert len({r["parameters"] for r in features.values()}) == 1
        rows[str(seed)] = features
        timing[str(seed)] = profile
        print(
            seed, {a: r["criterion_updates"] for a, r in features.items()}, flush=True
        )
    report = {
        "format": "visuaml-predictive-development-v1",
        "source": catalogue,
        "seeds": SEEDS,
        "runs": rows,
        "held_out_seed_forecast": forecast(rows),
    }
    text = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(text, encoding="utf8", newline="\n")
        OUT.with_name("local-predictive-development-profile.json").write_text(
            json.dumps(timing, indent=2) + "\n", encoding="utf8"
        )
    if args.reload:
        assert OUT.read_bytes() == text.encode()
    print(report["held_out_seed_forecast"], flush=True)


if __name__ == "__main__":
    main()
