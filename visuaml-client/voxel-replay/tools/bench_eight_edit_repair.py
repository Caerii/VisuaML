"""Compare verified repair and reconstruction on eight distinct writes."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

import bench_hybrid_long_version_stream as stream
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    stream.WRITES = 8
    stream.TOUCHED = 8
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    results = {policy: Counter() for policy in stream.POLICIES}
    for seed in SEEDS:
        model = HybridMemory().eval()
        model.load_state_dict(weights[f"{seed}:cross_context"])
        generator = torch.Generator().manual_seed(seed + 293716)
        for trial in range(24):
            item = episode(generator, stream.RECORDS, .65, batch=1)
            initial, events, store = stream.fixture(item, generator)
            policies = stream.POLICIES[trial % 4:] + stream.POLICIES[:trial % 4]
            for policy in policies:
                row = stream.read_stream(model, item, initial, events, store, policy)
                maximum = row.pop("max_offset_norm", 0.)
                results[policy].update(row)
                results[policy]["max_offset_norm"] = max(results[policy]["max_offset_norm"], maximum)
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "streams": 72, "writes_per_stream": 8, "results": results}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + "\n", encoding="utf8")
