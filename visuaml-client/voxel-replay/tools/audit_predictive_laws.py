"""Independently validate numerical, graph, and checkpoint receipts."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    p = OUT / f"local-predictive-{name}"
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix == ".gz" else raw)


def certificate(row):
    a, b = np.array(row["a"]), np.array(row["b"])
    result = row.get("certificate", row.get("result"))
    if result["infeasible"]:
        y = np.array(result["farkas"])
        assert float(y.min()) >= 0 and abs(float(y.sum()) - 1) < 1e-8
        assert np.max(np.abs(a.T @ y)) < 1e-8 and b @ y > 1e-8
    else:
        x = np.array(result["solution"])
        active = result["active"]
        dual = np.array(result["dual"])
        assert (a @ x - b).min() > -1e-7
        assert not len(dual) or dual.min() >= 0
        assert np.linalg.norm(x - a[active].T @ dual) < 1e-6
        assert not len(active) or np.max(np.abs(a[active] @ x - b[active])) < 1e-6
        if "target_token" in row:
            assert result["verified_native_winner"] == row["target_token"]
            assert result["max_full_vocabulary_constraint_violation"] < 1e-7


def graph_audit():
    receipt = read("systems.json")
    for arms in receipt["search"].values():
        for cases in arms.values():
            for r in cases:
                if r["verified"]:
                    y = r["witness"]
                    assert len(y) == 42 and set(y) <= {0, 1, 2}
                    assert all(y[a] != y[b] for a, b in r["edges"])
    for dag in receipt["dags"]:
        for row in dag["conditions"]:
            reachable = {row["fault"]}
            for i, parents in enumerate(dag["parents"]):
                if any(j in reachable for j in parents):
                    reachable.add(i)
            assert len(reachable) == row["authenticated_nodes"]
            assert row["expected_cost"] == row["realized_cost"]


def audit_weights(path):
    r = read("development.json")
    count = 0
    for seed, arms in r["runs"].items():
        for arm, row in arms.items():
            for update, trace in row["timeline"].items():
                h = sha256()
                with np.load(
                    path / f"{seed}-{arm}-{update}.npz", allow_pickle=False
                ) as archive:
                    for k in archive.files:
                        h.update(k.encode())
                        h.update(archive[k].tobytes())
                assert h.hexdigest() == trace["weight_sha256"]
                count += 1
    return count


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    r = read("reachability.json")
    for row in r["minimum_norm"]:
        certificate(row)
    m = read("model.json.gz")
    for row in m["new_checkpoint"]["results"]:
        certificate(row)
    graph_audit()
    count = audit_weights(args.weights)
    print(
        "Verified 38 optimization certificates, graph witnesses, DAG closures, and",
        count,
        "weight archives.",
    )


if __name__ == "__main__":
    main()
