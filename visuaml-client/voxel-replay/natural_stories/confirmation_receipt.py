"""Export aggregate full-coverage confirmation without raw reader or text data."""

from argparse import ArgumentParser
from pathlib import Path

from .audit import rescore
from .common import ATOL, CHECKPOINTS, DRAWS, digest, read, save


def summarize(path, suffix=""):
    record = read(path)
    return {
        alias: {
            "checkpoint": m["checkpoint"],
            "prediction_sha256": m["prediction_sha256"],
            "matched_words": m["matched_words"],
            "runtime_checks": m["checks"],
            "native_inference": m["native_inference"],
            "native_by_story": m["native_by_story"],
            "held_out": m["human"],
            "gates": m["gates"],
            "outcome": m["outcome"],
            "independent_loss_sum_audit": rescore(path.parent, alias, m, suffix),
        }
        for alias, m in record["models"].items()
    }


def aggregate(run, pilot, impact, scope):
    manifest = run / "manifest.json.gz"
    a = read(run / "alignment.json")
    new = read(manifest)
    assert a["manifest_sha256"] == digest(manifest)
    assert new["coverage"] == "all mutually eligible words"
    assert len(a["stories"]) == 10
    assert all(v["sampled"] == v["common_eligible"] for v in a["stories"].values())
    old_manifest = pilot / "manifest.json.gz"
    full = {r["id"]: r for r in new["rows"]}
    used = [r for r in read(old_manifest)["rows"]]
    assert all(r == full[r["id"]] for r in used)
    measurements = read(impact)
    assert measurements["manifest_sha256"] == digest(manifest)
    full_score = summarize(run / "results.json")
    novel = summarize(run / "results-excluded.json", "-excluded")
    assert set(full_score) == set(novel) == set(CHECKPOINTS)
    for alias, row in full_score.items():
        assert row["runtime_checks"]["cleanup"] == len(full)
        assert row["prediction_sha256"] == novel[alias]["prediction_sha256"]
        assert row["matched_words"] - novel[alias]["matched_words"] <= len(used)
        path = run / f"native-{alias}.json.gz"
        native = read(path)
        assert row["prediction_sha256"] == digest(path)
        assert a["manifest_sha256"] == native["manifest_sha256"]
        assert set(full) == {v["id"] for v in native["rows"]}
        for observation in native["rows"]:
            assert all(
                full[k]["story"] != observation["story"]
                for k in observation["structured_sources"]
            )
            assert all(
                len(observation["arms"][arm]["bits"]) == DRAWS
                for arm in ("isotropic", "structured")
            )
            if observation["matched"]:
                norms = observation["norms"]
                assert abs(norms["output"] - norms["svd"]) < ATOL
    return {
        "protocol_commit": scope,
        "full_manifest_sha256": digest(manifest),
        "pilot_manifest_sha256": digest(old_manifest),
        "words": len(full),
        "pilot_overlap": len(used),
        "alignment": a,
        "full": full_score,
        "without_pilot_items": novel,
        "alignment_impact": measurements,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for a in ("run", "pilot", "impact", "output"):
        p.add_argument(a, type=Path)
    p.add_argument("--protocol-commit", required=True)
    args = p.parse_args()
    save(
        args.output, aggregate(args.run, args.pilot, args.impact, args.protocol_commit)
    )
