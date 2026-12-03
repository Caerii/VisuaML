"""Test a read-gate intervention in versioned eight-write streams."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

import bench_hybrid_long_version_stream as stream
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode


@torch.no_grad()
def run(checkpoint, holdout_scale=1.0):
    if not 0 < holdout_scale <= 4:
        raise ValueError("Holdout scale must be greater than zero and at most four.")
    torch.set_num_threads(1)
    stream.WRITES, stream.TOUCHED = 8, 3
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    results = {name: Counter() for name in ("native_recall", "recall_with_edit_gate",
                                           "recall_with_context", "recall_with_both", "cross_context",
                                           "cross_with_recall_gate", "cross_with_recall_context",
                                           "cross_with_both", "cross_near_zero_context",
                                           "recall_edit_gate_near_zero_context")}
    by_seed = {}
    rebuild = {name: Counter() for name in results}
    for seed in SEEDS:
        seed_results = {name: Counter() for name in results}
        recall = weights[f"{seed}:recall"]
        cross = weights[f"{seed}:cross_context"]
        models = {}
        for name, state in (("native_recall", recall),
                            ("recall_with_edit_gate", {**recall, "attention_weight": cross["attention_weight"]}),
                            ("recall_with_context", {**recall, "nuisance": cross["nuisance"]}),
                            ("recall_with_both", {**recall, "attention_weight": cross["attention_weight"],
                                                  "nuisance": cross["nuisance"]}),
                            ("cross_context", cross),
                            ("cross_with_recall_gate", {**cross, "attention_weight": recall["attention_weight"]}),
                            ("cross_with_recall_context", {**cross, "nuisance": recall["nuisance"]}),
                            ("cross_with_both", {**cross, "attention_weight": recall["attention_weight"],
                                                 "nuisance": recall["nuisance"]}),
                            ("cross_near_zero_context", {**cross, "nuisance": torch.tensor(-20.)}),
                            ("recall_edit_gate_near_zero_context", {**recall,
                                "attention_weight": cross["attention_weight"], "nuisance": torch.tensor(-20.)})):
            model = HybridMemory().eval()
            model.load_state_dict(state)
            models[name] = model
        generator = torch.Generator().manual_seed(seed + 4169401)
        for trial in range(24):
            item = episode(generator, stream.RECORDS, .65, batch=1)
            initial, events, store = stream.fixture(item, generator)
            events = [(slot, wanted, torch.cat((noise[:1], noise[1:] * holdout_scale)), rejected, tick)
                      for slot, wanted, noise, rejected, tick in events]
            names = tuple(models)
            for name in names[trial % len(names):] + names[:trial % len(names)]:
                row = stream.read_stream(models[name], item, initial, events, store, "repair_rebuild")
                maximum = row.pop("max_offset_norm")
                seed_results[name].update(row)
                seed_results[name]["max_offset_norm"] = max(seed_results[name]["max_offset_norm"], maximum)
                control = stream.read_stream(models[name], item, initial, events, store, "rebuild")
                control.pop("max_offset_norm")
                rebuild[name].update(control)
        by_seed[str(seed)] = seed_results
        for name in results:
            maximum = seed_results[name].pop("max_offset_norm", 0.)
            results[name].update(seed_results[name])
            results[name]["max_offset_norm"] = max(results[name]["max_offset_norm"], maximum)
            seed_results[name]["max_offset_norm"] = maximum
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results,
            "by_seed": by_seed, "rebuild": rebuild, "holdout_scale": holdout_scale}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout-scale", type=float, default=1.0)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.holdout_scale), indent=2) + "\n", encoding="utf8")
