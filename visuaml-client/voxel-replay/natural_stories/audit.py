"""Independently rescore the saved errors and verify one-device native repeatability."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .common import ATOL, CHECKPOINTS, DRAWS, digest, read, save


def replay_audit(directory, replay, alias):
    p = directory / f"native-{alias}.json.gz"
    q = replay / p.name
    a, b = read(p), read(q)
    assert a["checks"] == b["checks"] and a["manifest_sha256"] == b["manifest_sha256"]
    maxerror = {}
    for x, y in zip(a["rows"], b["rows"], strict=True):
        assert (x["id"], x["matched"], x["n"], x["structured_sources"]) == (
            y["id"],
            y["matched"],
            y["n"],
            y["structured_sources"],
        )
        assert abs(x["previous_clean_bits"] - y["previous_clean_bits"]) < ATOL
        for name, arm in x["arms"].items():
            for k, v in arm.items():
                err = float(
                    np.max(np.abs(np.asarray(v) - np.asarray(y["arms"][name][k])))
                )
                assert err <= ATOL
                maxerror[k] = max(maxerror.get(k, 0.0), err)
            if "parts" in arm:
                assert abs(sum(arm["parts"]) - arm["bits"]) < ATOL
        for arm in ("isotropic", "structured"):
            assert len(x["arms"][arm]["bits"]) == DRAWS
        assert abs(x["norms"]["output"] - x["norms"]["svd"]) < ATOL
        assert not any(
            int(k.split(":")[1]) == x["story"] for k in x["structured_sources"]
        )
    return {
        "bit_identical": digest(p) == digest(q),
        "max_errors": maxerror,
        "repeat_sha256": digest(q),
    }


def rescore(directory, alias, report, suffix=""):
    modes = {}
    for mode in ("primary", "untrimmed", "strict"):
        losses = read(directory / f"private-loss-{alias}-{mode}{suffix}.json.gz")
        contrast = []
        for fold, receipt in zip(losses, report["human"][mode]["stories"], strict=True):
            n = sum(fold["count"])
            assert n == receipt["rows"]
            scores = {k: sum(value) / n for k, value in fold["sse"].items()}
            for k, v in scores.items():
                assert abs(v - receipt["losses"][k]) < 1e-12
            gain = scores["lexical"] - scores["clean"]
            contrast.append(scores["output"] - scores["structured"] - 0.10 * gain)
        assert (
            abs(
                float(np.mean(contrast))
                - report["human"][mode]["contrasts"]["threshold_adjusted"]["mean"]
            )
            < 1e-12
        )
        modes[mode] = len(contrast)
    return modes


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("replay", type=Path)
    args = p.parse_args()
    result = read(args.directory / "results.json")
    replay_score = read(args.replay / "results.json")
    receipt = {}
    for alias in CHECKPOINTS:
        receipt[alias] = replay_audit(args.directory, args.replay, alias)
        receipt[alias]["independent_rescore_story_counts"] = rescore(
            args.directory, alias, result["models"][alias]
        )
        a = result["models"][alias]
        b = replay_score["models"][alias]
        assert a["gates"] == b["gates"] and a["outcome"] == b["outcome"]
        error = max(
            abs(row["losses"][arm] - other["losses"][arm])
            for mode in a["human"]
            for row, other in zip(
                a["human"][mode]["stories"], b["human"][mode]["stories"], strict=True
            )
            for arm in row["losses"]
        )
        assert error < 1e-7
        receipt[alias]["repeated_score_same_gates"] = True
        receipt[alias]["max_repeated_story_mse_error"] = error
    save(args.directory / "repeatability.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
