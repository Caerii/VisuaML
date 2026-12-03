"""Measure sequential edit survival as the number of writes grows."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from bench_hybrid_refinement_gate import OBJECTIVES, logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, desired_labels, episode
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    totals = {}
    for objective in OBJECTIVES:
        totals[objective] = {}
        for writes in (1, 2, 4, 8):
            counts = Counter()
            start = perf_counter()
            for seed in SEEDS:
                model = HybridMemory().eval()
                model.load_state_dict(weights[f"{seed}:{objective}"])
                generator = torch.Generator().manual_seed(seed + 193827)
                for _ in range(192):
                    item = episode(generator, 14, 1.25, batch=1)
                    source = model.prefill(item.keys, item.old, item.chart_a)
                    queries = model.encode(item.keys, item.chart_b)[0]
                    patch = model.edit(source, item.replacements, writes, .65)[0]
                    predicted = logits(model, source, queries, patch).argmax(-1)
                    desired = desired_labels(item, writes)[0]
                    counts.update(episodes=1, joint=int(predicted.eq(desired).all()),
                                  updates=int(predicted[:writes].eq(desired[:writes]).all()),
                                  guards=int(predicted[writes:].eq(desired[writes:]).all()),
                                  clean=int(logits(model, source, queries, torch.zeros_like(patch))
                                            .argmax(-1).eq(item.old[0]).all()))
            counts["seconds"] = perf_counter() - start
            totals[objective][str(writes)] = counts
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.edit_scaling.{objective}", "motif", "Sequential edit survival",
                              tags=("recurrent_delta", "sequential_edits", objective),
                              evidence={"checkpoint_sha256": digest, "measurements": values,
                                        "scope": "held-out address shifts in synthetic hybrids"})
        for objective, values in totals.items()
    ])
    return {"checkpoint_sha256": digest, "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "totals": totals, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + "\n", encoding="utf8")
