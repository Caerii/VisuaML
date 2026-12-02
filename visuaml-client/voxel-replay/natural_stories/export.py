"""Promote license-safe aggregate receipts from an external research run."""

from argparse import ArgumentParser
import re
from pathlib import Path

from .common import digest, read, save

OUT = Path(__file__).resolve().parents[1] / "evidence"


def export(run, log):
    results = read(run / "results.json")
    official = log.read_text(encoding="utf-8-sig")
    printed = official[official.rindex("\n<xarray.Score ()>\n") :]
    nums = [float(v) for v in re.findall(r"array\(([\d.]+)\)", printed)]
    if len(nums) < 3:
        raise ValueError("Official score attributes were not recorded.")
    report = {
        "official": read(run / "clean-helper.json")
        | {
            "benchmark": "Futrell2018-pearsonr",
            "normalized": nums[0],
            "raw_pearsonr": nums[1],
            "ceiling": nums[2],
            "stdout_sha256": digest(log),
            "source": "pinned public benchmark API with verified packaged assembly in its local cache",
            "python": "3.11.14",
            "score_precision": "printed precision",
        },
        "alignment": read(run / "alignment.json"),
        "packaged_audit": read(run / "packaged-audit.json"),
        "repeatability": read(run / "repeatability.json"),
        "subject_adapter": read(run / "subject-adapter.json"),
        "seam": read(run / "seam.json"),
        "eligibility_audit_sha256": digest(run / "eligibility-private.json.gz"),
    }
    manifest = read(run / "manifest.json.gz")
    report["source_sha256"] = manifest["source_files"]
    results["source_and_validation"] = report
    for alias, r in results["models"].items():
        attrs = read(run / f"native-{alias}.json.gz")
        r["native_run"] = {
            k: attrs[k]
            for k in (
                "device",
                "dtype",
                "batch_limit",
                "checkpoint_files",
                "draws_per_matched_control",
                "folds",
            )
        }
    save(OUT / "local-natural-stories-reading.json", results)
    g = read(run / "predictive-model.json.gz")
    save(OUT / "local-predictive-model.json.gz", g)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("official_log", type=Path)
    a = p.parse_args()
    export(a.directory, a.official_log)
