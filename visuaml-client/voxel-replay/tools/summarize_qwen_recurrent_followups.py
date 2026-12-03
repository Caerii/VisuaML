"""Check and aggregate the native Qwen mediation and snapshot receipts on CPU."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean


RESTORATIONS = ("first_reader", "second_reader", "both_readers", "sham", "source")
RECALL_ARMS = ("reset", "stale_prompt", "text_retrieval", "selected", "matrices", "all", "stale_recurrent")
FACTORIAL_ARMS = ("reset", "recurrent_only", "attention_only", "both", "stale_attention",
                  "stale_recurrent", "text_retrieval")
RECALL_PROBES = ("immediate", "after_unrelated_text", "old_country")


def checked_rows(payload, key):
    rows = payload["rows"]
    if not rows or len({row[key] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty native receipts with unique case IDs.")
    return rows


def summarize_mediation(payload):
    families = defaultdict(list)
    excluded = Counter()
    for row in checked_rows(payload, "case"):
        if "excluded" in row:
            excluded[row["excluded"]] += 1
            continue
        if row["clean_sham"] != row["baseline"] or row["edited_replay_identity"] != row["source_edit"]:
            raise ValueError(f"Causal replay failed for {row['case']}.")
        final = row["ends_at"]
        edited = row["source_edit"]
        changes = {"source_edit": edited - row["baseline"]}
        for label, position in (("previous", max(0, final - 1)), ("final", final)):
            for i, name in enumerate(RESTORATIONS):
                changes[f"{label}_{name}_restoration"] = edited - row["restore_arms"][f"{position}:{i}"]
        changes["late_rescue_after_early_restoration"] = (
            row["early_restore_with_late_rescue"] - row["early_joint_restore"]
        )
        changes["late_reads_into_clean"] = row["clean_with_edited_late_reads"] - row["baseline"]
        changes["final_joint_interaction"] = row["final_joint_interaction"]
        families[row["family"]].append({"case": row["case"], "changes": changes})
    return {"checkpoint": payload["checkpoint"], "excluded": dict(excluded), "families": {
        name: {"n": len(rows), "examples": rows, "mean_logit_changes": {
            key: fmean(row["changes"][key] for row in rows) for key in rows[0]["changes"]
        }} for name, rows in families.items()
    }}


def checksum(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def summarize_recall(payload, path):
    factorial = payload.get("experiment") == "cache_factorial"
    arms = FACTORIAL_ARMS if factorial else RECALL_ARMS
    excluded = Counter()
    exact = {arm: dict.fromkeys(RECALL_PROBES, 0) for arm in arms}
    stale = {arm: dict.fromkeys(RECALL_PROBES[:2], 0) for arm in arms}
    included = []
    for row in checked_rows(payload, "id"):
        if "excluded" in row:
            excluded[row["excluded"]] += 1
            continue
        if set(row["arms"]) != set(arms):
            raise ValueError(f"Unexpected recall arms for case {row['id']}.")
        if factorial and row["arms"]["both"] != row["arms"]["text_retrieval"]:
            raise ValueError(f"The complete cache copy changed the source replay for case {row['id']}.")
        included.append(row["id"])
        for arm, output in row["arms"].items():
            for probe in RECALL_PROBES:
                key = "old_country" if probe == "old_country" else "code"
                match = output[probe]["tokens"] == row["expected_token_ids"][key]
                if output[probe]["exact"] is not match:
                    raise ValueError(f"Inconsistent exact-answer flag for {row['id']}/{arm}/{probe}.")
                exact[arm][probe] += match
            for probe in RECALL_PROBES[:2]:
                stale[arm][probe] += output[probe]["tokens"] == row["expected_token_ids"]["stale_code"]
    summary = {"checkpoint": payload["checkpoint"], "included": included, "excluded": dict(excluded),
               "exact_counts": exact, "stale_code_counts": stale}
    if factorial:
        return summary
    portable = payload.get("portable_snapshot")
    if included:
        if not checksum(path.with_suffix(".npz"), payload["snapshot_sha256"]):
            raise ValueError("The reference snapshot does not match its checksum.")
        if portable is None or portable["case_id"] != included[0] or not portable["rejects_stale_version"]:
            raise ValueError("Portable snapshot does not describe the first eligible case.")
        snapshot = path.with_suffix(".vmsnap")
        if snapshot.stat().st_size != portable["bytes"] or not checksum(snapshot, portable["sha256"]):
            raise ValueError("The portable snapshot does not match its receipt.")
    return {**summary, "portable_snapshot": portable, "reference_snapshot_sha256": payload["snapshot_sha256"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mediation", type=Path)
    parser.add_argument("recall", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-factorial", type=Path)
    args = parser.parse_args()
    result = {
        "mediation": summarize_mediation(json.loads(args.mediation.read_text(encoding="utf8"))),
        "versioned_recall": summarize_recall(json.loads(args.recall.read_text(encoding="utf8")), args.recall),
    }
    if args.cache_factorial:
        result["cache_factorial"] = summarize_recall(json.loads(args.cache_factorial.read_text(encoding="utf8")),
                                                     args.cache_factorial)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
