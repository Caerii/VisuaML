"""Manipulate routing noise alignment while holding covariance spectra fixed."""

from argparse import ArgumentParser
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-routing-alignment.json"
SEED = 74213
WIDTH = 36
DRAWS = 49152
SIZES = (2, 6, 12, 18)
LOW, HIGH = 0.28, 0.85


def gaussian_prediction(n, sigma):
    nodes, weights = np.polynomial.hermite.hermgauss(96)
    cdf = np.array([0.5 * erfc(-(1 / sigma + sqrt(2) * z) / sqrt(2)) for z in nodes])
    return float(np.dot(weights, cdf ** (n - 1)) / sqrt(np.pi))


def score_accuracy(rng, n):
    prototypes = np.eye(WIDTH)[:n]
    target = rng.integers(n, size=DRAWS)
    noise = rng.standard_normal((DRAWS, WIDTH))
    scenario = {}
    for label, signal, nuisance in (
        ("aligned_high", HIGH, LOW),
        ("aligned_low", LOW, HIGH),
    ):
        sigma = np.array([signal] * n + [nuisance] * n + [0.5] * (WIDTH - 2 * n))
        x = prototypes[target] + noise * sigma
        scores = x @ prototypes.T
        top = scores.argmax(1)
        empirical = float((top == target).mean())
        prediction = gaussian_prediction(n, signal)
        pair = (target + 1) % n
        index = np.arange(DRAWS)
        observed_pair = float((scores[index, target] < scores[index, pair]).mean())
        predicted_pair = 0.5 * erfc(1 / (2 * signal))
        signs = np.where(np.arange(WIDTH) % 2 == 0, 1, -1)
        rotated = (x[:, ::-1] * signs) @ (prototypes[:, ::-1] * signs).T
        assert np.array_equal(scores, rotated)
        assert (
            abs(empirical - prediction) < 0.01
            and abs(observed_pair - predicted_pair) < 0.01
        )
        scenario[label] = {
            "accuracy": empirical,
            "predicted_accuracy": prediction,
            "pair_error": observed_pair,
            "predicted_pair_error": predicted_pair,
            "covariance_eigenvalues": np.sort(sigma**2).tolist(),
            "variance_along_pair_difference": 2 * signal**2,
            "rotation_preserved_every_prediction": True,
        }
    assert (
        scenario["aligned_high"]["covariance_eigenvalues"]
        == scenario["aligned_low"]["covariance_eigenvalues"]
    )
    return {
        "classes": n,
        "gram_eigenvalues": np.linalg.eigvalsh(prototypes @ prototypes.T).tolist(),
        "scenarios": scenario,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    rows = [score_accuracy(rng, n) for n in SIZES]
    data = (
        json.dumps(
            {
                "format": "visuaml-routing-alignment-v1",
                "width": WIDTH,
                "seed": SEED,
                "draws_per_condition": DRAWS,
                "results": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for row in rows:
        print(
            row["classes"],
            {
                k: (v["accuracy"], v["predicted_accuracy"])
                for k, v in row["scenarios"].items()
            },
        )
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced the controlled alignment intervention.")


if __name__ == "__main__":
    main()
