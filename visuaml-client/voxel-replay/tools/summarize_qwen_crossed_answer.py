"""Summarize aligned, control-qualified write-direction exchange results."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median


def compare(rows, a, b):
    gained, lost = [], []
    for entity, arms in rows:
        if arms[a]["exact"] != arms[b]["exact"]:
            (gained if arms[b]["exact"] else lost).append(entity)
    return {"gained": gained, "lost": lost}


def repeated_decodes(results):
    repeated, reused, differing, seconds = 0, 0, 0, 0.
    for row in results:
        for measurement in row.get("measurements", {}).values():
            seen = {}
            for label, candidate in measurement["candidates"].items():
                basis, name = label.split("_", maxsplit=1)
                key = basis, tuple(candidate["coordinates"])
                if key in seen:
                    if candidate.get("verification_reused", False):
                        reused += 1
                    else:
                        repeated += 1
                        differing += candidate["reads"] != seen[key]
                        seconds += measurement["seconds"][basis]["verify"][name]
                else:
                    seen[key] = candidate["reads"]
    return {"repeated_candidates": repeated, "reused_candidates": reused, "different_native_readbacks": differing,
            "seconds_in_repeated_native_verification": seconds}


def summarize(receipt):
    out = {"checkpoint": receipt["checkpoint"], "attempted_pairs": len(receipt["results"]),
           "verification_reuse": repeated_decodes(receipt["results"])}
    measured = {name: [(row["entity"], row["measurements"][name]["candidates"])
                       for row in receipt["results"] if name in row.get("measurements", {})]
                for name in ("shared", "distinct")}
    paired = set(dict(measured["shared"])) & set(dict(measured["distinct"]))
    out["paired_control_qualified"] = sorted(paired)
    for index, name in enumerate(measured):
        records = measured[name]
        block = {"control_qualified": sum(row["controls"][index].get("eligible", False) for row in receipt["results"]),
                 "measured": len(records), "scores": {}, "comparisons": {}}
        if records:
            for arm in records[0][1]:
                items = [entry[arm] for _, entry in records]
                block["scores"][arm] = {
                    "joint": sum(item["exact"] for item in items),
                    "canonical": sum(item["reads"]["target"]["exact"] and item["reads"]["archive"]["exact"]
                                     for item in items),
                    "paired_joint": sum(entry[arm]["exact"] for case, entry in records if case in paired),
                    "median_norm": median(item["pre_cast_norm"] for item in items),
                }
                if "selected" in items[0]:
                    block["scores"][arm]["noncenter_selected"] = sum(item["selected"] != 0 for item in items)
            for a, b in (("own_reconstruction", "crossed_reconstruction"),
                         ("own_reconstruction", "crossed_direct_transfer"),
                         ("own_reconstruction", "own_whole_answer"),
                         ("own_first_token", "own_whole_answer"),
                         ("crossed_reconstruction", "crossed_whole_answer")):
                block["comparisons"][f"{a} -> {b}"] = compare(records, a, b)
        out[name] = block
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize(json.loads(path.read_text(encoding="utf8"))) for path in args.receipts], indent=2))
