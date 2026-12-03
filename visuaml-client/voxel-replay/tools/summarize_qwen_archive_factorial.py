"""Summarize paired archive controls, geometry, and native verification."""

from argparse import ArgumentParser
import json
from math import dist, hypot
from pathlib import Path
from statistics import median


def exact(reads, *probes):
    return all(reads[probe]["exact"] for probe in probes)


def eligible(outcomes):
    return exact(outcomes["old"], "target", "archive", "audit_target", "audit_archive") and exact(
        outcomes["corrected"], "target", "audit_target"
    )


def summarize(receipt):
    families = ("shared", "distinct")
    arms = ("reconstruction", "fixed", "frozen")
    geometries = ("fixed", "frozen")
    rows = receipt["results"]
    conditions = {}
    for identity in families:
        attempts = [row["conditions"][identity] for row in rows]
        included = [case for case in attempts if "outcomes" in case]
        good = [case for case in included if eligible(case["outcomes"])]
        scores = {}
        for arm in arms:
            all_reads = [case["outcomes"][arm] for case in included]
            eligible_reads = [case["outcomes"][arm] for case in good]
            scores[arm] = {
                "target_both": sum(exact(reads, "target", "audit_target") for reads in all_reads),
                "archive_both": sum(exact(reads, "archive", "audit_archive") for reads in all_reads),
                "joint": sum(exact(reads, "target", "archive", "audit_target", "audit_archive") for reads in all_reads),
                "joint_eligible": sum(exact(reads, "target", "archive", "audit_target", "audit_archive")
                                      for reads in eligible_reads),
                "eligible_archive_losses": sum(not exact(reads, "archive", "audit_archive") for reads in eligible_reads),
            }
            if arm in geometries:
                predicted = [case for case in good if case["geometry"][arm]["predicted_target_pair"] > 0.]
                scores[arm]["eligible_predicted_pair_flip"] = len(predicted)
                scores[arm]["predicted_pair_flip_and_native_first"] = sum(
                    case["outcomes"][arm]["target"]["tokens"][0] == case["answers"]["target"][0]
                    for case in predicted
                )
                scores[arm]["predicted_pair_flip_and_joint"] = sum(
                    exact(case["outcomes"][arm], "target", "archive", "audit_target", "audit_archive")
                    for case in predicted
                )
        conditions[identity] = {"attempted": len(attempts), "included": len(included), "eligible": len(good),
                                "scores": scores}

    paired = [row for row in rows if all("outcomes" in row["conditions"][identity] for identity in families)]
    geometry = {}
    for name in geometries:
        pairs = [(row["conditions"]["shared"]["geometry"][name], row["conditions"]["distinct"]["geometry"][name])
                 for row in paired]
        values = [(a["cosine"], b["cosine"], a["null_gain_fraction"], b["null_gain_fraction"])
                  for a, b in pairs if all(item[key] is not None for item in (a, b)
                                           for key in ("cosine", "null_gain_fraction"))]
        geometry[name] = {
            "pairs": len(values),
            "cos_median": [median(v[i] for v in values) if values else None for i in (0, 1)],
            "null_fraction_median": [median(v[i] for v in values) if values else None for i in (2, 3)],
            "distinct_has_more_null_gain_fraction": sum(v[3] > v[2] for v in values),
        }
    frozen_guard_is_fixed = {
        identity: sum(row["conditions"][identity]["geometry"]["fixed"]["rivals"][1] ==
                      row["conditions"][identity]["geometry"]["frozen"]["rivals"][1] for row in paired)
        for identity in families
    }
    jointly_eligible = [row["entity"] for row in paired
                        if all(eligible(row["conditions"][identity]["outcomes"]) for identity in families)]
    return {"checkpoint": receipt["checkpoint"], "conditions": conditions, "paired_geometry": geometry,
            "paired_eligible_entities": jointly_eligible, "frozen_guard_is_fixed": frozen_guard_is_fixed}


def summarize_reader(receipt):
    identities = {}
    for identity in ("shared", "distinct"):
        cells = [row["conditions"][identity] for row in receipt["results"]
                 if "baseline" in row["conditions"][identity]]
        arms = {}
        for name in receipt["clamps"]:
            relative, absolute = {}, {}
            for probe in ("target", "archive"):
                changes = [dist(cell[name][probe], cell["baseline"][probe]) for cell in cells]
                ratios = [change / hypot(*cell["baseline"][probe])
                          for change, cell in zip(changes, cells, strict=True) if hypot(*cell["baseline"][probe])]
                relative[probe] = median(ratios) if ratios else None
                absolute[probe] = median(changes) if changes else None
            arms[name] = {"relative_row_shift_medians": relative, "absolute_row_shift_medians": absolute,
                          "null_gain_delta_median": median(cell[name]["null_gain"] - cell["baseline"]["null_gain"]
                                                          for cell in cells) if cells else None}
        identities[identity] = {"evaluated": len(cells), "clamps": arms,
                                "max_abs_zero_edit_margin_shift": max(
                                    (abs(shift) for cell in cells for arm in cell.values()
                                     for shift in arm["baseline_margin_shift"]), default=0.)}
    return {"checkpoint": receipt["checkpoint"], "reader": identities}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    parser.add_argument("--reader", action="store_true")
    args = parser.parse_args()
    analyze = summarize_reader if args.reader else summarize
    print(json.dumps([analyze(json.loads(path.read_text(encoding="utf8"))) for path in args.receipts], indent=2))
