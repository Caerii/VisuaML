"""Route frozen ring circuits from noisy demonstrations and test abstention."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import platform

import numpy as np
import torch

from demonstration_routing import compatible_routes, excludes_zero, probe_order
from evaluate_ring_learning_components import (
    ADAPT_EXAMPLES, ADAPT_STEPS, CHANNELS, RUNS, STEPS, TRAIN_EXAMPLES, RingLearner,
    examples, learn, targets,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "ring-context-routing.json"
ROUTES = ("shared-only", "gated-difference", "signed-routing")
NOVEL = "two-scales"
BUDGETS = (1, 2, 4)
POLICIES = ("random", "disagreement")
POOL = 12
CALIBRATION = 16
TEST_EPISODES = 10
NOISE = .08


def target_components(family, x):
    y = targets(family, x)
    aligned = targets(family, x[:, ::-1])[:, ::-1]
    return (y + aligned) / 2, (y - aligned) / 2


def candidate_bank(rule, seed):
    base = RingLearner("separate-components", rule, 1, seed).eval()
    source = examples(ROUTES[0], seed + 1200, TRAIN_EXAMPLES, 7)
    learn(base.first, source, STEPS)
    bank = []
    for family in ROUTES[1:]:
        model = deepcopy(base)
        adapt = examples(family, seed + 1800, ADAPT_EXAMPLES, 11)
        learn(model, adapt, ADAPT_STEPS, parameters=tuple(model.second.parameters()), paired=False)
        bank.append(model.second)
    return base.first, bank


@torch.no_grad()
def learned_responses(shared, directional, x):
    tensor = torch.from_numpy(x)
    even = shared(tensor).numpy()
    odd = np.stack((np.zeros_like(even), *(head(tensor).numpy() for head in directional)))
    return even, odd


def probes(prediction, rng):
    return {"random": rng.permutation(prediction.shape[1])[:max(BUDGETS)].tolist(),
            "disagreement": list(probe_order(prediction, max(BUDGETS)))}


def calibrate(shared, bank, rng):
    """Estimate one upper-tail prediction residual per route and probe policy."""
    residuals = defaultdict(list)
    for _ in range(CALIBRATION):
        x = rng.normal(size=(POOL, 11, CHANNELS))
        _, prediction = learned_responses(shared, bank, x)
        orders = probes(prediction, rng)
        for route, family in enumerate(ROUTES):
            _, observed = target_components(family, x)
            observed += rng.uniform(-NOISE, NOISE, size=observed.shape)
            losses = np.square(prediction[route] - observed)
            for policy, order in orders.items():
                for budget in BUDGETS:
                    residuals[policy, budget, route].append(float(np.sqrt(losses[order[:budget]].mean())))
    return {policy: {budget: [float(np.quantile(residuals[policy, budget, route], .90, method="higher"))
                                for route in range(len(ROUTES))] for budget in BUDGETS} for policy in POLICIES}


def exact_fixture():
    """Bounded-error check with exact dyadic responses and known model coverage."""
    models = np.array([[[0., 0.], [0., 0.], [0., 0.]],
                       [[0., 0.], [0., .5], [.5, 0.]],
                       [[0., 0.], [0., -.5], [.5, .5]]])
    noise = np.array([.0625, -.0625])
    orders = probe_order(models, 3)
    assert orders[0] == 1
    one = [compatible_routes(models[:, 1], models[route, 1] + noise, [.0625] * 3)
           for route in range(len(models))]
    silent = compatible_routes(models[:, 0], noise, [.0625] * 3)
    outside = compatible_routes(models[:, 1], [2., 2.], [.0625] * 3)
    assert [decision.route for decision in one] == [0, 1, 2]
    assert silent.candidates == (0, 1, 2) and not outside.candidates
    assert not excludes_zero(noise, .0625) and excludes_zero(models[1, 1] + noise, .0625)
    return {"tolerance": .0625, "active_order": list(orders), "identified_routes": [d.route for d in one],
            "silent_candidates": list(silent.candidates), "outside_candidates": list(outside.candidates)}


def test_bank(rule, seed):
    shared, bank = candidate_bank(rule, seed)
    limits = calibrate(shared, bank, np.random.default_rng(seed + 42000))
    rng = np.random.default_rng(seed + 51000)
    rows = []
    for episode in range(TEST_EPISODES):
        x = rng.normal(size=(POOL, 13, CHANNELS))
        # The model sees no task symbol. Here identical target responses
        # make even an exact observer unable to distinguish the three tasks.
        silent = x.copy()
        silent[..., 1] = 0
        query = rng.normal(size=(32, 24, CHANNELS))
        even, query_predictions = learned_responses(shared, bank, query)
        for group, contexts, families in (("ordinary", x, (*ROUTES, NOVEL)),
                                           ("silent", silent, ROUTES)):
            _, prediction = learned_responses(shared, bank, contexts)
            orders = probes(prediction, rng)
            if group == "silent":
                assert all(np.count_nonzero(target_components(family, contexts)[1]) == 0 for family in ROUTES)
            # Use the same measurement noise for every task counterfactual.
            noise = rng.uniform(-NOISE, NOISE, size=prediction.shape[1:])
            for family in families:
                y = target_components(family, contexts)[1] + noise
                query_target = targets(family, query)
                query_losses = np.mean(np.square(even[None] + query_predictions - query_target), axis=(1, 2))
                exact = ROUTES.index(family) if family in ROUTES else None
                outcomes = []
                for policy, order in orders.items():
                    for budget in BUDGETS:
                        selection = order[:budget]
                        observations = y[selection]
                        decision = compatible_routes(prediction[:, selection], observations, limits[policy][budget])
                        forced = int(np.argmin(decision.rms_errors))
                        fallback = 0 if decision.route is None else decision.route
                        witness = excludes_zero(observations, NOISE)
                        # Proof of direction excludes only the zero route. Empirical
                        # residuals still decide the identity of the learned circuit.
                        directional = tuple(route for route in decision.candidates if route != 0)
                        guarded = directional[0] if witness and len(directional) == 1 else None
                        if family == ROUTES[0] or group == "silent":
                            assert guarded is None and not witness
                        outcomes.append({"policy": policy, "budget": budget, "probes": selection,
                                         "routes": list(decision.candidates), "forced": forced,
                                         "mse": float(query_losses[fallback]), "direction_witness": witness,
                                         "guarded_route": guarded,
                                         "guarded_mse": float(query_losses[0 if guarded is None else guarded])})
                rows.append({"group": group, "family": family, "episode": episode, "exact_route": exact,
                             "query_mse_by_route": query_losses.tolist(), "outcomes": outcomes})
    return {"rule": rule, "seed": seed, "calibrated_limits": limits, "episodes": rows}


def summarize(banks):
    totals = defaultdict(Counter)
    losses = defaultdict(list)
    guarded_losses = defaultdict(list)
    for bank in banks:
        for row in bank["episodes"]:
            expected = row["exact_route"]
            cohort = row["group"] if row["group"] == "silent" else "novel" if expected is None else row["family"]
            for outcome in row["outcomes"]:
                key = f"{cohort}/{outcome['policy']}/{outcome['budget']}"
                count = totals[key]
                candidates = outcome["routes"]
                count["total"] += 1
                count["abstain"] += len(candidates) != 1
                count["no_match"] += len(candidates) == 0
                count["applied_directional"] += len(candidates) == 1 and candidates[0] != 0
                count["direction_witness"] += outcome["direction_witness"]
                picked = outcome["guarded_route"]
                count["guarded_directional"] += picked is not None
                if cohort not in ("silent", "novel"):
                    count["correct_confident"] += candidates == [expected]
                    count["incorrect_confident"] += len(candidates) == 1 and candidates[0] != expected
                    count["correct_forced"] += outcome["forced"] == expected
                    count["correct_guarded"] += picked == expected
                    count["incorrect_guarded"] += picked is not None and picked != expected
                losses[key].append(outcome["mse"])
                guarded_losses[key].append(outcome["guarded_mse"])
    return {key: {**counts, "median_query_mse_with_shared_fallback": float(np.median(losses[key])),
                  "median_guarded_query_mse": float(np.median(guarded_losses[key]))}
            for key, counts in sorted(totals.items())}


def main():
    parser = ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    banks = [test_bank(rule, seed) for rule in ("softmax", "signed") for seed in RUNS]
    report = {"format": "visuaml-ring-context-routing-v1", "routes": list(ROUTES), "budgets": list(BUDGETS),
              "configuration": {"calibration_episodes": CALIBRATION, "test_episodes": TEST_EPISODES,
                                "probe_pool": POOL, "measurement_noise_cap": NOISE},
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "numpy": np.__version__, "threads": torch.get_num_threads()},
              "exact_fixture": exact_fixture(), "banks": banks, "summary": summarize(banks)}
    if args.write:
        # Keep the full decision traces, one compact row per bank and a readable summary.
        header = json.dumps({key: value for key, value in report.items() if key != "banks"}, indent=2)
        raw_banks = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in banks)
        OUT.write_text(header[:-2] + ',\n  "banks": [\n' + raw_banks + "\n  ]\n}\n",
                       encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(json.dumps(report)) == json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced the complete routing replay.")
    for key, value in report["summary"].items():
        if key.endswith("/4"):
            print(key, value)


if __name__ == "__main__":
    main()
