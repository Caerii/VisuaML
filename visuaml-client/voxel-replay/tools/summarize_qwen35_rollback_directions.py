"""Summarize matched live edits and their subsequent native rollback traces."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median


CANONICAL = ("target", "archive")
ALL_CUES = (*CANONICAL, "audit_target", "audit_archive")


def exact(rows, cues=CANONICAL):
    return all(rows[cue]["exact"] for cue in cues)


def summarize(rows, paths):
    trials = {row["entity"]: row["trial"] for row in rows if "trial" in row}
    summary = {"cases": len(rows), "qualified": len(trials), "arms": {}}
    if not trials:
        return summary
    summary["median_design_seconds"] = median(x["design_seconds"] for x in trials.values())
    summary["median_verify_seconds"] = median(x["verify_seconds"] for x in trials.values())
    names = next(iter(trials.values()))["arms"]
    paired_by_arm = {}
    for name in names:
        summary["arms"][name] = entry = {
            "exact_live": sum(exact(x["arms"][name]["live"]) for x in trials.values()),
            "exact_live_all_cues": sum(exact(x["arms"][name]["live"], ALL_CUES) for x in trials.values()),
            "matched_first_contrasts": sum(x["arms"][name]["matched_live"] for x in trials.values()),
            "paths": {},
        }
        for path in paths:
            paired = {}
            for entity, trial in trials.items():
                anchor = trial["arms"]["anchor"]
                arm = trial["arms"][name]
                clean = trial["clean_after_interlude"][path]
                if arm["matched_live"] and all(exact(read) for read in (clean, anchor["live"], arm["live"])):
                    paired[entity] = (anchor[path], arm[path])
            paired_by_arm[name, path] = paired
            canonical = [arm["canonical_residue"] - base["canonical_residue"] for base, arm in paired.values()]
            audit = [arm["audit_residue"] - base["audit_residue"] for base, arm in paired.values()]
            entry["paths"][path] = {
                "paired": len(paired), "entities": list(paired),
                "exact_reset": sum(exact(arm["reads"]) for _, arm in paired.values()),
                "exact_reset_all_cues": sum(exact(arm["reads"], ALL_CUES) for _, arm in paired.values()),
                "canonical_trace_wins": sum(value < 0 for value in canonical),
                "audit_trace_wins": sum(value < 0 for value in audit),
                "median_canonical_trace_delta": median(canonical) if paired else None,
                "median_audit_trace_delta": median(audit) if paired else None,
            }
    summary["constrained_vs_orthogonal"] = {}
    for path in paths:
        constrained = paired_by_arm["constrained", path]
        orthogonal = paired_by_arm["orthogonal", path]
        common = constrained.keys() & orthogonal.keys()
        summary["constrained_vs_orthogonal"][path] = {
            "paired": len(common),
            "canonical_wins": sum(constrained[k][1]["canonical_residue"] < orthogonal[k][1]["canonical_residue"]
                                  for k in common),
            "audit_wins": sum(constrained[k][1]["audit_residue"] < orthogonal[k][1]["audit_residue"]
                              for k in common),
        }
    return summary


def receipt_summary(receipt):
    rows = receipt["results"]
    return {"checkpoint": receipt["checkpoint"], **{
        cohort: summarize([row for row in rows if cohort == "all" or row["cohort"] == cohort], receipt["interludes"])
        for cohort in ("all", "prior", "fresh")
    }}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([receipt_summary(json.loads(path.read_bytes())) for path in args.receipts], indent=2))
