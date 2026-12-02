"""Independently validate numeric certificates and longitudinal artifacts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def certs(path):
    record = json.loads(path.read_text(encoding="utf8"))
    feasible = infeasible = 0
    for row in record["affine"]:
        a = np.array(row["A"])
        b = np.array(row["bounds"])
        maximum = row["coefficient_box"]
        proof = row["proof"]
        if proof["infeasible"]:
            y = np.array(proof["farkas"])
            # The support bound explicitly allows small stationarity residuals.
            assert y.min() >= 0 and b @ y > maximum * np.abs(a.T @ y).sum()
            infeasible += 1
        else:
            x, dual = np.array(proof["solution"]), np.array(proof["dual"])
            active = np.array(proof["active"], dtype=np.intp)
            assert np.abs(x).max() <= maximum + 1e-8
            assert np.min(a @ x - b) >= -1e-8
            assert (dual >= 0).all()
            assert np.linalg.norm(x - a[active].T @ dual) < 1e-6
            assert (np.abs((a[active] @ x - b[active]) * dual) < 1e-6).all()
            feasible += 1
    return {"feasible": feasible, "infeasible": infeasible}


def weights(evidence, directory):
    record = json.loads(evidence.read_text(encoding="utf8"))
    total = 0
    for run, stages in record["development"]["runs"].items():
        seed, arm = run.split("/")
        for step, value in stages.items():
            path = directory / f"scope-{arm}-{seed}-{step}.npz"
            assert sha256(path.read_bytes()).hexdigest() == value["checkpoint_sha256"]
            with np.load(path, allow_pickle=False) as data:
                assert all(np.isfinite(data[k]).all() for k in data.files)
                assert (
                    sum(data[k].size for k in data.files)
                    == record["development"]["parameter_count_per_arm"]
                )
            total += 1
    return total


def repairs(path):
    record = json.loads(path.read_text(encoding="utf8"))
    workloads = record["workloads"]
    assert len(workloads) == 54
    for name, variants in workloads.items():
        n = int(name.split("/")[0])
        full = variants["full"]
        assert full["node_evaluations"] == n * (record["updates_per_workload"] + 1)
        assert full["measured_hashes"] == 0
        assert (
            len(
                {
                    variants[k]["node_evaluations"]
                    for k in ("scan", "reverse", "verified")
                }
            )
            == 1
        )
        assert variants["reverse"]["edge_reads"] == variants["verified"]["edge_reads"]
        assert variants["verified"]["measured_hashes"] > 0
        assert variants["verified"]["postcheck_rejected_corruption"]
    return len(workloads)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    results = {
        v: certs(args.evidence / f"local-h3-{v}.json")
        for v in ("geometry", "task-pair")
    }
    results["weight_archives"] = weights(
        args.evidence / "local-h4-h5-development.json", args.weights
    )
    results["repair_workloads"] = repairs(
        args.evidence / "local-h6-dynamic-repair.json"
    )
    print(json.dumps(results, indent=2))
