"""Run an identical held-out regression on three RT alignments."""

from argparse import ArgumentParser
from hashlib import sha1
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import pandas as pd

from .common import CHECKPOINTS, PACKAGED_SHA1, digest, read, save
from .prepare import sentence_starts
from .score import crossfit, interval


def compare(trials, predictors, outcomes, variants):
    """Fit on other texts, giving each training text equal weight."""
    trials = trials.reset_index(drop=True)
    groups = trials.story.to_numpy()
    readers = pd.factorize(trials.reader)[0]
    grouped = {}
    for held in sorted(set(groups)):
        test = groups == held
        train = ~test
        counts = trials.loc[train, "story"].value_counts()
        weights = trials.loc[train, "story"].map(1 / counts).to_numpy()
        losses = {}
        for outcome in outcomes:
            y = np.log(trials[outcome].to_numpy())
            for name, columns in variants.items():
                x = predictors[:, columns]
                beta, offsets, population = crossfit(
                    x[train], y[train], readers[train], weights
                )
                u = np.r_[offsets, population][np.minimum(readers[test], len(offsets))]
                losses[f"{outcome}/{name}"] = float(
                    np.mean((x[test] @ beta + u - y[test]) ** 2)
                )
        grouped[int(held)] = losses
    return grouped


def run(corpus, assembly, predictions):
    if sha1(assembly.read_bytes()).hexdigest() != PACKAGED_SHA1:
        raise ValueError("Unexpected packaged checksum")
    with Dataset(assembly) as data:
        times = data["data"][:].filled(np.nan)
        i, j = np.where(np.isfinite(times))
        story, zone = (np.asarray(data[k][:]) for k in ("story_id", "word_id"))
        pack_starts = set(
            zip(
                story[data["word_within_sentence_id"][:] == 1],
                zone[data["word_within_sentence_id"][:] == 1],
                strict=True,
            )
        )
        raw = pd.DataFrame(
            {
                "story": story[i],
                "zone": zone[i],
                "reader": np.asarray(data["subject_id"][:])[j],
                "package": times[i, j],
            }
        )
    correct = pd.read_csv(
        corpus / "naturalstories_RTS/processed_RTs.tsv",
        sep="\t",
        usecols=["item", "zone", "WorkerId", "RT"],
    )
    correct = correct.rename(
        columns={"item": "story", "WorkerId": "reader", "RT": "correct"}
    )
    keys = ["story", "zone", "reader"]
    common = raw.merge(correct, on=keys, validate="one_to_one").merge(
        correct.assign(zone=correct.zone - 1).rename(columns={"correct": "ahead"}),
        on=keys,
        validate="one_to_one",
    )
    common = common[common.package.between(100, 3000, inclusive="neither")]
    manifest_path = predictions / "manifest.json.gz"
    manifest = {row["id"]: row for row in read(manifest_path)["rows"]}
    outcomes = ("correct", "package", "ahead")
    variants = {
        "lexical": list(range(9)),
        "current": [*range(9), 9],
        "lag": [*range(9), 10],
        "both": list(range(11)),
    }
    report = {}
    for alias in CHECKPOINTS:
        native = read(predictions / f"native-{alias}.json.gz")
        if native["manifest_sha256"] != digest(manifest_path):
            raise ValueError("Native manifest mismatch")
        rows = native["rows"]
        locations = pd.DataFrame(
            {
                "story": [manifest[r["id"]]["story"] for r in rows],
                "zone": [manifest[r["id"]]["zone"] for r in rows],
                "row": range(len(rows)),
            }
        )
        matched = common.merge(locations, on=["story", "zone"], validate="many_to_one")
        features = np.array(
            [
                manifest[r["id"]]["lexical"]
                + [r["arms"]["clean"]["bits"], r["previous_clean_bits"]]
                for r in rows
            ]
        )
        folds = compare(matched, features[matched.row], outcomes, variants)
        gains = {
            f"{y}/{v}": [x[f"{y}/lexical"] - x[f"{y}/{v}"] for x in folds.values()]
            for y in outcomes
            for v in variants
            if v != "lexical"
        }
        report[alias] = {
            "trials": len(matched),
            "readers": int(matched.reader.nunique()),
            "words": int(matched.row.nunique()),
            "held_out_mse": folds,
            "incremental_gains": {k: interval(v) for k, v in gains.items()},
            "package_minus_correct_gain": {
                v: interval(np.array(gains[f"package/{v}"]) - gains[f"correct/{v}"])
                for v in variants
                if v != "lexical"
            },
        }
    starts = sentence_starts(corpus)
    return {
        "packaged_sha1": PACKAGED_SHA1,
        "manifest_sha256": digest(manifest_path),
        "sentence_starts": {
            "corrected": len(starts),
            "packaged": len(pack_starts),
            "matched": len(pack_starts & starts),
        },
        "models": report,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("corpus", "assembly", "predictions", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    save(args.output, run(args.corpus, args.assembly, args.predictions))
