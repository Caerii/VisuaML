"""Summarize native recall, probe error, and protected response geometry."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import fmean

import numpy as np

import _visuaml_source  # noqa: F401
from visuaml.fast_weights import linear_guard_limit


def summarize(receipt):
    rows = [row for row in receipt["results"] if "outcomes" in row]
    if not rows:
        raise ValueError("No evaluated cases.")
    scores = {}
    passes = {}
    for arm in rows[0]["outcomes"]:
        score = dict(admission=0, admission_with_fit_archive=0, fit_archive_lost=0,
                     hidden_target=0, hidden_joint=0, country_lost=0,
                     hidden_guard_lost=0, hidden_guard_eligible=0, corrected_hidden_eligible=0,
                     joint_among_hidden_eligible=0, charged_seconds=0.)
        errors = []
        passes[arm] = set()
        for row in rows:
            reads = row["outcomes"][arm]["reads"]
            old = row["outcomes"]["old"]["reads"]
            corrected = row["outcomes"]["corrected_text"]["reads"]
            country_lost = old["country"]["exact"] and not reads["country"]["exact"]
            guard_lost = old["hidden_guard"]["exact"] and not reads["hidden_guard"]["exact"]
            admission = reads["completion"]["exact"] and reads["question"]["exact"] and not country_lost
            archive_lost = old["fit_guard"]["exact"] and not reads["fit_guard"]["exact"]
            hidden_joint = admission and reads["hidden_target"]["exact"] and not guard_lost
            if hidden_joint:
                passes[arm].add(row["entity"])
            eligible = corrected["hidden_target"]["exact"] and old["hidden_guard"]["exact"]
            score["admission"] += admission
            score["admission_with_fit_archive"] += admission and not archive_lost
            score["fit_archive_lost"] += archive_lost
            score["hidden_target"] += reads["hidden_target"]["exact"]
            score["hidden_joint"] += hidden_joint
            score["country_lost"] += country_lost
            score["hidden_guard_lost"] += guard_lost
            score["hidden_guard_eligible"] += old["hidden_guard"]["exact"]
            score["corrected_hidden_eligible"] += eligible
            score["joint_among_hidden_eligible"] += eligible and hidden_joint
            seconds = row["seconds"]
            score["charged_seconds"] += seconds["prefill"] + seconds["geometry"] + seconds["verify"][arm]
            fitted_arm = "protected" if arm == "protected_norm_reconstruction" else arm
            if fitted_arm in seconds["fit"]:
                score["charged_seconds"] += seconds["sense"] + seconds["fit"][fitted_arm]
            if arm in row["predicted_fit_margins"]:
                actual = row["outcomes"][arm]["fit_pair_margins"]
                errors.append(abs(np.subtract(actual, row["predicted_fit_margins"][arm])))
        if errors:
            score["mean_abs_fit_margin_error"] = np.mean(errors, axis=0).tolist()
        scores[arm] = score
    geometry = []
    for row in rows:
        target, guard = np.asarray(row["jacobian"])
        target_norm, guard_norm = np.linalg.norm(target), np.linalg.norm(guard)
        cross = float(target @ guard / (target_norm * guard_norm)) if target_norm and guard_norm else None
        origin = row["fit_measurements"][0][0]
        null_gain, _ = linear_guard_limit(target, guard, radius=1.)
        tolerant_gain, _ = linear_guard_limit(target, guard, radius=1., guard_tolerance=.25)
        protected_pair = row["outcomes"]["protected"]["fit_pair_margins"][0]
        geometry.append({"entity": row["entity"], "target_guard_cosine": cross,
                         "unit_ball_target_gain": float(target_norm),
                         "unit_ball_guard_null_target_gain": null_gain,
                         "unit_ball_quarter_logit_guard_target_gain": tolerant_gain,
                         "guard_null_can_flip_pair_in_linear_model": bool(origin + null_gain > 0),
                         "protected_pair_positive": protected_pair > 0,
                         "sense_seconds": row["seconds"]["sense"]})
    protected = passes["protected"]
    matched = passes["protected_norm_reconstruction"]
    return {"checkpoint": receipt["checkpoint"], "attempted": len(receipt["results"]), "evaluated": len(rows),
            "scores": scores, "geometry": geometry,
            "paired_hidden_joint": {"protected_only": sorted(protected - matched),
                                    "matched_reconstruction_only": sorted(matched - protected)},
            "mean_sense_seconds": fmean(row["sense_seconds"] for row in geometry)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize(json.loads(path.read_text(encoding="utf8"))) for path in args.receipts],
                     indent=2, allow_nan=False))
