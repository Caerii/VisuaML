"""Cross-fit log reading times and compare paired story-level effects."""

from argparse import ArgumentParser
from collections import defaultdict
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .common import CHECKPOINTS, digest, key, read, save


def crossfit(x, y, readers, weights):
    # Frisch-Waugh projection onto the complement of reader indicators.
    n = int(readers.max()) + 1
    mass = np.bincount(readers, weights, minlength=n)
    means = np.stack([np.bincount(readers, weights * v, minlength=n) for v in x.T], 1)
    target = np.bincount(readers, weights * y, minlength=n)
    means /= np.maximum(mass[:, None], 1e-12)
    target /= np.maximum(mass, 1e-12)
    weighted = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(
        (x - means[readers]) * weighted[:, None],
        (y - target[readers]) * weighted,
        rcond=None,
    )
    offsets = target - means @ beta
    population = float(np.average(y - x @ beta, weights=weights))
    offsets[mass == 0] = population
    return beta, offsets, population


def interval(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    half = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    dist = [
        abs(np.mean(x * np.array(s))) for s in itertools.product((-1, 1), repeat=len(x))
    ]
    return {
        "mean": mean,
        "ci95": [mean - half, mean + half],
        "sign_flip_two_sided_p": float(np.mean(np.array(dist) >= abs(mean) - 1e-14)),
        "loo_range": [
            float((x.sum() - x.max()) / (len(x) - 1)),
            float((x.sum() - x.min()) / (len(x) - 1)),
        ],
    }


def native_test(rows, held):
    other = [r for r in rows if r["story"] != held]
    cut = float(
        np.quantile(
            [r["arms"]["donor"]["bits"] - r["arms"]["clean"]["bits"] for r in other],
            0.75,
        )
    )
    sample = [r for r in rows if r["story"] == held]
    eligible = [
        r
        for r in sample
        if r["arms"]["donor"]["bits"] - r["arms"]["clean"]["bits"] >= cut
    ]
    if not eligible:
        raise ValueError(f"No context-sensitive matched word in story {held}.")

    def summarize(group):
        pairs = []
        for r in group:
            a = r["arms"]

            def field(arm):
                return np.mean(a[arm]["bits"])

            pairs.append(
                [
                    field("donor") - field("clean"),
                    field("output") - field("clean"),
                    field("output") - field("structured"),
                    field("output") - field("isotropic"),
                    a["clean"]["donor_kl"] - a["full"]["donor_kl"],
                    a["donor"]["clean_kl"] - a["rescue"]["clean_kl"],
                ]
            )
        return np.mean(pairs, axis=0).tolist()

    return {
        "training_q75": cut,
        "eligible": len(eligible),
        "all": len(sample),
        "subset_contrasts": summarize(eligible),
        "all_contrasts": summarize(sample),
    }


def vbits(row):
    arms = row["arms"]
    return {a: np.atleast_1d(v["bits"]) for a, v in arms.items()}


def fold_score(trials, rows, manifest, held, arms):
    train = trials[trials.story != held]
    test = trials[trials.story == held]
    counts = train.story.value_counts()
    weight = train.story.map(1.0 / counts).to_numpy()
    x = np.array([manifest[r["id"]]["lexical"] for r in rows], dtype=float)
    v = np.array([[r["arms"]["clean"]["bits"], r["previous_clean_bits"]] for r in rows])
    x_aug = np.column_stack((x, v))
    seq = train.row.to_numpy()
    seq_test = test.row.to_numpy()
    y = train.target.to_numpy()
    truth = test.target.to_numpy()
    seen = train.reader.to_numpy()
    target_reader = test.reader.to_numpy()
    b0, u0, i0 = crossfit(x[seq], y, seen, weight)
    b, u, pop = crossfit(x_aug[seq], y, seen, weight)

    def offset(values, fallback):
        return np.r_[values, fallback][np.minimum(target_reader, len(values))]

    clean = x_aug[seq_test] @ b + offset(u, pop)
    baseline = x[seq_test] @ b0 + offset(u0, i0)
    losses = {"lexical": (baseline - truth) ** 2, "clean": (clean - truth) ** 2}
    for arm in arms:
        values = np.stack([vbits(r)[arm] for r in rows])[seq_test]
        amended = clean[:, None] + b[-2] * (values - v[seq_test, 0, None])
        losses[arm] = ((amended - truth[:, None]) ** 2).mean(-1)
    unique, codes = np.unique(target_reader, return_inverse=True)
    cost = {arm: np.bincount(codes, weights=y).tolist() for arm, y in losses.items()}
    subjects = {
        "reader": unique.tolist(),
        "count": np.bincount(codes).tolist(),
        "sse": cost,
    }
    return {
        "rows": len(test),
        "unique_readers": len(unique),
        "losses": {a: float(v.mean()) for a, v in losses.items()},
        "augmented_coefficients": b.tolist(),
        "subjects": subjects,
    }


def human_contrasts(loss):
    gain = loss["lexical"] - loss["clean"]
    out = loss["output"] - loss["clean"]
    return {
        "clean_gain": gain,
        "output_impairment": out,
        "structured_extra": loss["output"] - loss["structured"],
        "isotropic_extra": loss["output"] - loss["isotropic"],
        "threshold_adjusted": loss["output"] - loss["structured"] - 0.1 * gain,
    }


def reader_sensitivity(stories, alias, mode):
    ids = sorted({i for story in stories for i in story["subjects"]["reader"]})
    position = {i: j for j, i in enumerate(ids)}
    rng = np.random.default_rng(key("reader-bootstrap", alias, mode))
    info = []
    for row in stories:
        s = row["subjects"]
        j = [position[i] for i in s["reader"]]
        info.append(
            (j, np.array(s["count"]), {arm: np.array(v) for arm, v in s["sse"].items()})
        )
    samples = defaultdict(list)
    for _ in range(2000):
        count = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        take = rng.integers(len(stories), size=len(stories))
        measures = []
        for index in take:
            j, n, cost = info[index]
            w = count[j]
            den = w @ n
            if den:
                measures.append(
                    human_contrasts({k: float(w @ v / den) for k, v in cost.items()})
                )
        for k in measures[0]:
            samples[k].append(float(np.mean([r[k] for r in measures])))
    return {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in samples.items()}


def model_score(directory, alias, manifest, trials, exclude=()):
    path = directory / f"native-{alias}.json.gz"
    native = read(path)
    if native["manifest_sha256"] != digest(directory / "manifest.json.gz"):
        raise ValueError("Native predictions and stimulus manifest differ.")
    assert (
        len({r["id"] for r in native["rows"]}) == len(manifest) == len(native["rows"])
    )
    assert {r["id"] for r in native["rows"]} == manifest.keys()
    rows = [r for r in native["rows"] if r["matched"] and r["id"] not in exclude]
    locations = pd.DataFrame(
        [{"id": r["id"], "story": r["story"], "row": i} for i, r in enumerate(rows)]
    )
    trial = trials.merge(locations, on="id", validate="many_to_one")
    trial["target"] = np.log(trial.RT)
    variants = {
        "primary": trial.RT.gt(100) & trial.RT.lt(3000),
        "untrimmed": trial.RT.gt(0),
        "strict": trial.RT.gt(150) & trial.RT.lt(2000),
    }
    stories = sorted({r["story"] for r in rows})
    arms = [arm for arm in rows[0]["arms"] if arm != "clean"]
    outcomes = {}
    natives = [native_test(rows, s) for s in stories]
    labels = [
        "donor_minus_clean",
        "output_minus_clean",
        "output_minus_structured",
        "output_minus_isotropic",
        "full_donor_kl_reduction",
        "rescue_clean_kl_reduction",
    ]
    native_inference = {
        subset: {
            k: interval([r[subset][i] for r in natives]) for i, k in enumerate(labels)
        }
        for subset in ("subset_contrasts", "all_contrasts")
    }
    for label, mask in variants.items():
        parts = [
            fold_score(trial[mask], rows, manifest, story, arms) for story in stories
        ]
        contrasts = [human_contrasts(x["losses"]) for x in parts]
        summary = {k: interval([r[k] for r in contrasts]) for k in contrasts[0]}
        outcomes[label] = {
            "stories": [
                {"story": k, **{a: b for a, b in row.items() if a != "subjects"}}
                for k, row in zip(stories, parts, strict=True)
            ],
            "contrasts": summary,
            "joint_story_reader_ci95": reader_sensitivity(parts, alias, label),
        }
        save(
            directory
            / f"private-loss-{alias}-{label}{'-excluded' if exclude else ''}.json.gz",
            [r["subjects"] for r in parts],
        )
    primary = outcomes["primary"]["contrasts"]
    n = native_inference["subset_contrasts"]
    gates = {
        "clean_gain": primary["clean_gain"]["ci95"][0] > 0,
        "positive_donor": n["donor_minus_clean"]["ci95"][0] > 0
        and n["full_donor_kl_reduction"]["ci95"][0] > 0,
        "native_output": all(n[k]["ci95"][0] > 0 for k in labels[1:4]),
        "iso_rt": primary["isotropic_extra"]["ci95"][0] > 0,
        "structured_threshold_adjusted": primary["threshold_adjusted"]["ci95"][0] > 0,
    }
    if all(gates.values()):
        outcome = "primary gates pass; check stability before generalizing"
    elif not gates["clean_gain"] or not gates["positive_donor"]:
        outcome = "inconclusive: predictive or manipulation prerequisite failed"
    elif primary["threshold_adjusted"]["ci95"][1] < 0:
        outcome = "threshold ruled out under the fixed cross-fit comparison"
    else:
        outcome = "inconclusive at the prespecified threshold"
    print(alias, gates, outcome, flush=True)
    return {
        "checkpoint": native["checkpoint"],
        "prediction_sha256": digest(path),
        "matched_words": len(rows),
        "checks": native["checks"],
        "native_by_story": natives,
        "native_inference": native_inference,
        "human": outcomes,
        "gates": gates,
        "outcome": outcome,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--alias", choices=CHECKPOINTS, action="append")
    parser.add_argument("--exclude-manifest", type=Path)
    args = parser.parse_args()
    m = {r["id"]: r for r in read(args.directory / "manifest.json.gz")["rows"]}
    trials = pd.read_csv(args.directory / "private-trials.csv.gz")
    exclude = set()
    if args.exclude_manifest:
        exclude = {r["id"] for r in read(args.exclude_manifest)["rows"]}
        if not exclude or not exclude <= m.keys():
            raise ValueError(
                "Exclusion manifest must name a nonempty subset of registered items."
            )
    models = {
        a: model_score(args.directory, a, m, trials, exclude)
        for a in (args.alias or list(CHECKPOINTS))
    }
    save(
        args.directory / ("results-excluded.json" if exclude else "results.json"),
        {
            "format": "visuaml-natural-stories-v1",
            "primary_checkpoint": "qwen",
            "effect_threshold_clean_gain_fraction": 0.1,
            **(
                {
                    "excluded_manifest_sha256": digest(args.exclude_manifest),
                    "excluded_words": len(exclude),
                }
                if exclude
                else {}
            ),
            "models": models,
        },
    )
