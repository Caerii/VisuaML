"""Aggregate a pair of native protected-edit receipts without loading either model."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


def receipt(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in document["rows"]}
    if len(rows) != len(document["rows"]):
        raise ValueError("Duplicate case IDs")
    if document.get("trace_sha256"):
        raw = path.with_suffix(".jsonl")
        with raw.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != document["trace_sha256"]:
            raise ValueError("The raw trace does not match the receipt checksum")
    for row in rows.values():
        if "arms" in row and row["identity"] != row["clean"]:
            raise ValueError("The no-op restore differed from the clean replay")
    return document, rows


def matched_summary(source, target):
    a, rows_a = receipt(source)
    b, rows_b = receipt(target)
    if (a["head"], a["layers"]) != (b["head"], b["layers"]):
        raise ValueError("The two receipts use different state locations")
    if rows_a.keys() != rows_b.keys():
        raise ValueError("The two receipts do not contain the same attempted case IDs")
    usable = []
    for i, one in rows_a.items():
        other = rows_b[i]
        if one["case"] != other["case"]:
            raise ValueError(f"Frozen case {i} differs across receipts")
        if "arms" not in one or "arms" not in other:
            continue
        if one["arms"].keys() != other["arms"].keys():
            raise ValueError(f"Frozen control arms differ on case {i}")
        if (one["clean"]["token"], one["clean"]["code"]["tokens"]) != (
            other["clean"]["token"], other["clean"]["code"]["tokens"]
        ):
            raise ValueError(f"The enrolled answer or code token IDs differ for case {i}")
        hits = set()
        for run in (one, other):
            for arm in (run["intact_donor"], *run["arms"].values()):
                if arm["hit"]:
                    hits.add(arm["token"])
                if arm["paraphrase_hit"] and "paraphrase_token" in arm:
                    hits.add(arm["paraphrase_token"])
        if len(hits) > 1:
            raise ValueError(f"The donor answer token IDs differ for case {i}")
        usable.append(i)

    def summarize(rows):
        arms = {}
        if usable:
            for name in rows[usable[0]]["arms"]:
                values = [rows[i]["arms"][name] for i in usable]
                deltas = [value["margin"]-rows[i]["clean"]["margin"] for i, value in zip(usable, values, strict=True)]
                if not all(math.isfinite(delta) for delta in deltas):
                    raise ValueError("Nonfinite factual margin")
                geometry = [layer for value in values for layer in value["math"]]
                arms[name] = {
                    "fact_hits": sum(value["hit"] for value in values),
                    "paraphrase_hits": sum(value["paraphrase_hit"] for value in values),
                    "exact_recall": sum(value["code"]["exact"] for value in values),
                    "median_fact_margin_change": statistics.median(deltas),
                    "fixed_operator_guard_read_change_max": max(layer["guard_read_change"] for layer in geometry),
                }
        return {"exclusions": dict(Counter(row["excluded"] for row in rows.values() if "excluded" in row)),
                "intact_donor_hits": sum(rows[i]["intact_donor"]["hit"] for i in usable), "arms": arms}

    return {"paired_case_ids": usable,
            "models": {a["checkpoint"]: summarize(rows_a), b["checkpoint"]: summarize(rows_b)}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(matched_summary(args.source, args.target), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
