"""Attribute fresh-context failures after verified writes and fallback."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

import bench_hybrid_long_version_stream as stream
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode


@torch.no_grad()
def run(checkpoint):
    stream.WRITES, stream.TOUCHED = 8, 8
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    counts = Counter()
    for seed in SEEDS:
        model = HybridMemory().eval()
        model.load_state_dict(weights[f"{seed}:cross_context"])
        generator = torch.Generator().manual_seed(seed + 293716)
        for _ in range(24):
            item = episode(generator, stream.RECORDS, .65, batch=1)
            initial, events, _ = stream.fixture(item, generator)
            anchor = model.prefill(item.keys, initial, item.chart_a)
            offset = torch.zeros_like(anchor.recurrent)
            for index, (slot, wanted, noise, _, _) in enumerate(events):
                queries = model.encode(item.keys.expand(len(noise), -1), noise)
                proposed = stream.patch(model, anchor, offset, slot, wanted, queries[:1], counts)
                rebuilt = proposed is None
                if rebuilt:
                    anchor = model.prefill(item.keys, wanted[None], item.chart_a)
                    offset = torch.zeros_like(offset)
                else:
                    offset = proposed
                predictions = logits(model, anchor, queries[1:], offset[0]).argmax(-1)
                for correct in predictions.eq(wanted):
                    last = not bool(correct[slot])
                    older = not bool(correct[:slot].all())
                    untouched = not bool(correct[slot + 1:].all())
                    failed = not bool(correct.all())
                    counts.update(reads=1, failed=failed, latest_wrong=last, older_wrong=older,
                                  untouched_wrong=untouched, multiple_groups=int(last + older + untouched > 1),
                                  after_rebuild_reads=int(rebuilt), after_rebuild_failed=int(rebuilt and failed),
                                  after_patch_reads=int(not rebuilt), after_patch_failed=int(not rebuilt and failed),
                                  older_only=int(older and not last and not untouched))
    assert counts["reads"] == 1728 and counts["failed"] == 110
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "counts": counts}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + "\n", encoding="utf8")
