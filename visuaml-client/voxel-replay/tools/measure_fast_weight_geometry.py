"""Compare direction-sensitive traces against scalar memory retention baselines."""
import argparse
import json
from pathlib import Path

import numpy as np

from fast_weight_math import contributions


def run(path):
    rows = []
    with np.load(path, allow_pickle=False) as data:
        labels = sorted(key.removesuffix("_pre") for key in data.files if key.endswith("_pre"))
        for label in labels:
            def get(name):
                return data[f"{label}_{name}"].astype(np.float64)

            before, after = get("pre"), get("post")
            key, value, decay, strength, query = (
                get(name) for name in ("key", "value", "retention", "strength", "query")
            )
            # Read-support ranks use the exact same conditional reference.
            _, writes = contributions(before[0], key, value, decay, strength, query[-1])
            norms = np.linalg.norm(writes, axis=1)
            largest = set(np.argsort(norms)[-5:])
            suffix_decay = np.ones(len(decay))
            suffix_decay[:-1] = np.cumprod(decay[1:][::-1])[::-1]
            magnitude = np.linalg.norm(value, axis=1) * strength
            naive_direction = np.abs(key @ query[-1])
            scores = {
                "recency": np.arange(len(decay)),
                "scalar_decay_and_magnitude": magnitude * suffix_decay,
                "scalar_decay_and_fixed_query": magnitude * suffix_decay * naive_direction,
            }
            first_basis = np.linalg.svd(after[len(after) // 3], full_matrices=False)[0][:, :4]
            last_basis = np.linalg.svd(after[-1], full_matrices=False)[0][:, :4]
            cosines = np.clip(np.linalg.svd(first_basis.T @ last_basis, compute_uv=False), 0, 1)
            rows.append({
                "trace": label, "positions": len(decay), "top_count": len(largest),
                "hits": {k: len(largest & set(np.argsort(v)[-5:])) for k, v in scores.items()},
                "key_subspace_angles_deg": np.degrees(np.arccos(cosines)).tolist(),
            })
    return {"rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operands", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.operands), indent=2, allow_nan=False) + "\n", encoding="utf8")
