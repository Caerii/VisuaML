"""Recheck fixed-spectrum Gaussian alignment across held-out generators."""

from argparse import ArgumentParser
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate_routing_alignment import gaussian_prediction

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-alignment-replication.json"
)
SEEDS = (14593, 31627, 40271)
WIDTHS = (32, 64)
CLASSES = (3, 8, 15)
PRIORS = ("uniform", "zipf")
DRAWS = 32768


def experiment(seed, width, n, prior):
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, width, n, PRIORS.index(prior)])
    )
    p = np.ones(n) if prior == "uniform" else 1.0 / np.arange(1, n + 1) ** 1.4
    p /= p.sum()
    targets = rng.choice(n, size=DRAWS, p=p)
    noise = rng.standard_normal((DRAWS, n))
    arms = []
    for sigma, rest in ((0.24, 0.83), (0.83, 0.24)):
        # The readout uses the first n coordinates; the other n carry the swapped noise.
        eig = np.sort(
            np.array(
                [sigma * sigma] * n + [rest * rest] * n + [0.5**2] * (width - 2 * n)
            )
        )
        scores = noise * sigma
        scores[np.arange(DRAWS), targets] += 1.0
        accuracy = float((scores.argmax(-1) == targets).mean())
        estimate = gaussian_prediction(n, sigma)
        assert abs(accuracy - estimate) < 0.012
        arms.append(
            {
                "signal_noise": sigma,
                "covariance_eigenvalues": eig.tolist(),
                "accuracy": accuracy,
                "predicted": estimate,
            }
        )
    assert arms[0]["covariance_eigenvalues"] == arms[1]["covariance_eigenvalues"]
    return {
        "seed": seed,
        "width": width,
        "classes": n,
        "prior": prior,
        "priors": p.tolist(),
        "arms": arms,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    tests = [
        experiment(*settings)
        for settings in itertools.product(SEEDS, WIDTHS, CLASSES, PRIORS)
    ]
    report = {
        "format": "visuaml-alignment-replication-v1",
        "draws": DRAWS,
        "conditions": tests,
    }
    text = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    print(
        "Matched conditions",
        len(tests),
        "maximum absolute prediction error",
        max(abs(a["accuracy"] - a["predicted"]) for t in tests for a in t["arms"]),
        flush=True,
    )
    if args.write:
        OUT.write_text(text, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == text.encode()
        print("Reproduced all matched-spectrum generator conditions.")


if __name__ == "__main__":
    main()
