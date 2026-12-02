"""Independently audit the raw evidence from the six functional motif phases."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def load(name):
    return json.loads((ROOT / f"local-{name}.json").read_bytes())


def real_models():
    r = load("functional-geometry")
    grid = r["grid"]
    for alias, data in r["models"].items():
        archived = data["responses"]["archived"]
        n = sum(len(x["rows"]) for x in archived)
        impossible = 0
        relabel_impossible = 0
        for bank in archived:
            for b in bank["batches"]:
                assert all(
                    v < 0.0
                    for v in b["arms"]["learned"]["curve"][grid.index(1.0)]["margin"]
                )
                for name in ("learned", "relabel"):
                    a = b["arms"][name]
                    for row, h in enumerate(a["intervals"]):
                        if not h["possible"]:
                            assert all(p["margin"][row] <= 0.0005 for p in a["curve"])
                            impossible += name == "learned"
                            relabel_impossible += name == "relabel"
                        for gain, p in zip(grid, a["curve"], strict=True):
                            if p["margin"][row] > 0.0005:
                                assert h["possible"] and gain >= h["minimum"] - 1e-5
                                assert (
                                    h["maximum"] is None or gain <= h["maximum"] + 1e-5
                                )
        assert relabel_impossible == 0
        arms = data["geometry"]["arms"]
        for key in ("readout_null_-1", "readout_null_+1"):
            assert arms[key]["changes"] == 0 and arms[key]["score_shift_max"] < 1e-10
        compiler = data["compiler"]
        protected = compiler["native_protected"]
        for stats in compiler["arms"].values():
            flags = stats["authorized"][0]
            expected = sum(
                flags[i] and bool(r["wrappers"])
                for i, r in enumerate(compiler["fixtures"])
            )
            assert expected == stats["curve"][0]["protected_allowed"]
            observed = sum(a != b for i, (a, b) in protected.items() if flags[int(i)])
            assert observed == stats["protected_tokens_changed"]
        print(alias, "archived failures", n, "direction excludes target", impossible)


def proposal_and_repair():
    r = load("verified-proposals")
    for name, arm in r["study"]["workflow"].items():
        for case in arm["cases"]:
            row = case["result"]
            if "masks" not in row:
                assert not row["returned"]
                continue
            matches = all(
                sum(w * b for w, b in zip(weights, mask, strict=True)) == wanted
                for weights, mask, wanted in zip(
                    case["weights"], row["masks"], case["targets"], strict=True
                )
            )
            assert matches == row["correct"] == row["global_check"]
            if name != "incomplete":
                assert row["returned"] == matches
        assert (
            sum(x["result"]["correct"] for x in arm["cases"])
            == arm["summary"]["correct"]
        )
    for depth in load("certificate-dependency-repair")["results"]:
        expected = sum(sum(x) for x in depth["initial_sources"])
        assert depth["local"]["final"] == depth["restart"]["final"] == expected
        assert (
            depth["local"]["work"] + depth["unchanged_certificates"]
            == depth["node_count"]
        )
        assert depth["bounded"]["local"]["returned"]
    acquisition = load("catalogue-acquisition")
    assert all(
        not row["passed"]
        for study in acquisition["results"].values()
        for arm in study.values()
        for row in arm.values()
    )


def main():
    real_models()
    proposal_and_repair()
    print(
        "Verified response intervals, native authorization effects, independent sums, and acquisition gates."
    )


if __name__ == "__main__":
    main()
