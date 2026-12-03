"""Compare one versus two calibration contexts on fresh version streams."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

import bench_hybrid_long_version_stream as stream
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode


def older_failures(correct, previously_written, current_slot):
    """Count queries with a failed previously written, different record."""
    prior = sorted(previously_written - {current_slot})
    return int((~correct[:, prior].all(-1)).sum())


@torch.no_grad()
def run(checkpoint, seed_offset=388427, touched=8, holdout_scale=1.0, objective="cross_context"):
    if not 0 < holdout_scale <= 4:
        raise ValueError("Holdout scale must be greater than zero and at most four.")
    torch.set_num_threads(1)
    stream.WRITES, stream.TOUCHED = 8, touched
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    results = {name: Counter() for name in ("one", "two", "hard", "late", "state", "state_hard", "rebuild")}
    paired = {name: Counter() for name in ("hard_vs_two", "state_hard_vs_state")}
    stream_differences = {name: [] for name in paired}
    by_seed = {}
    for seed in SEEDS:
        seed_results = {name: Counter() for name in results}
        model = HybridMemory().eval()
        model.load_state_dict(weights[f"{seed}:{objective}"])
        generator = torch.Generator().manual_seed(seed + seed_offset)
        for trial in range(24):
            outcomes = {}
            item = episode(generator, stream.RECORDS, .65, batch=1)
            initial, events, _ = stream.fixture(item, generator)
            events = [(slot, wanted, torch.cat((noise[:1], noise[1:] * holdout_scale)), rejected, tick)
                      for slot, wanted, noise, rejected, tick in events]
            extra = [1.25 * F.normalize(torch.randn(1, stream.RECORDS, item.chart_a.shape[-1],
                                                    generator=generator), dim=-1) for _ in events]
            names = ("one", "two", "hard", "late", "state", "state_hard", "rebuild")
            for name in names[trial % 7:] + names[:trial % 7]:
                counts = seed_results[name]
                outcomes[name] = []
                start = perf_counter()
                anchor = model.prefill(item.keys, initial, item.chart_a)
                offset = torch.zeros_like(anchor.recurrent)
                counts["prefills"] += 1
                previously_written = set()
                for index, ((slot, wanted, noise, _, _), extra_chart) in enumerate(zip(events, extra, strict=True)):
                    readers = model.encode(item.keys.expand(len(noise), -1), noise)
                    if name == "rebuild":
                        candidate = None
                    else:
                        calibration = readers[:1]
                        if (name in ("two", "hard") or (name == "late" and index >= 4)
                                or (name in ("state", "state_hard") and float(offset.norm()) >= 1.0)):
                            chart = extra_chart * 1.5 if name in ("hard", "state_hard") else extra_chart
                            calibration = torch.cat((calibration, model.encode(item.keys, chart)))
                            counts["extra_checks"] += 1
                        candidate = stream.patch(model, anchor, offset, slot, wanted, calibration, counts)
                    if candidate is None:
                        anchor = model.prefill(item.keys, wanted[None], item.chart_a)
                        offset = torch.zeros_like(offset)
                        counts["prefills"] += 1
                    else:
                        offset = candidate
                        counts["patches"] += 1
                    correct = logits(model, anchor, readers[1:], offset[0]).argmax(-1).eq(wanted)
                    counts["reads"] += len(correct)
                    counts["joint"] += int(correct.all(-1).sum())
                    outcomes[name].extend(correct.all(-1).tolist())
                    for chart, ok in enumerate(correct.all(-1)):
                        counts[f"chart_{chart + 1}_joint"] += int(ok)
                    counts[f"step_{index + 1}_joint"] += int(correct.all(-1).sum())
                    counts["older_fail"] += older_failures(correct, previously_written, slot)
                    previously_written.add(slot)
                counts["seconds"] += perf_counter() - start
            for label, first, second in (("hard_vs_two", "hard", "two"),
                                         ("state_hard_vs_state", "state_hard", "state")):
                stream_differences[label].append(sum(outcomes[first]) - sum(outcomes[second]))
                for a, b in zip(outcomes[first], outcomes[second], strict=True):
                    paired[label].update(both=int(a and b), gained=int(a and not b),
                                         lost=int(b and not a), neither=int(not a and not b))
        by_seed[str(seed)] = seed_results
        for name in results:
            results[name].update(seed_results[name])
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results,
            "by_seed": by_seed, "paired": paired, "stream_differences": stream_differences,
            "seed_offset": seed_offset, "touched": touched, "holdout_scale": holdout_scale, "objective": objective}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-offset", type=int, default=388427)
    parser.add_argument("--touched", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--holdout-scale", type=float, default=1.0)
    parser.add_argument("--objective", choices=("recall", "local", "cross_context"), default="cross_context")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.seed_offset, args.touched, args.holdout_scale, args.objective), indent=2) + "\n", encoding="utf8")
