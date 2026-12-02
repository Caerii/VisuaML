"""Test candidate time-resolved paths from one recurrent read to another."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path

import torch

from qwen_fast_weight_lab import CONFIRMATION
from qwen_memory_cases import directional
from trace_qwen_memory_edit import Experiment


SOURCE = (16, 4)
DESTINATIONS = ((17, 12), (20, 4), (20, 3))


def record_reads(exp, cache, suffix, candidates, base=None, restore_at=()):
    observed = defaultdict(list)
    width = exp.head_width
    groups = defaultdict(list)
    for layer, head in (SOURCE, *DESTINATIONS):
        groups[layer].append(head)

    def hook(layer, heads):
        position = 0
        def capture(module, args):
            nonlocal position
            value = args[0]
            for head in heads:
                span = slice(head * width, (head + 1) * width)
                observed[layer, head].append(value[0, 0, span].clone().float())
            if layer == SOURCE[0] and position in restore_at:
                value = value.clone()
                span = slice(SOURCE[1] * width, (SOURCE[1] + 1) * width)
                value[0, 0, span] = base[SOURCE][position]
            position += 1
            return (value, *args[1:])
        return capture

    with ExitStack() as stack:
        for i, heads in groups.items():
            projection = exp.layers[i].linear_attn.out_proj
            handle = projection.register_forward_pre_hook(hook(i, heads))
            stack.callback(handle.remove)
        margin = exp.margin(exp.replay(suffix, cache), candidates)[0]
    return margin, {head: torch.stack(rows) for head, rows in observed.items()}


@torch.inference_mode()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    for case in directional(CONFIRMATION):
        item = exp.prepare(case)
        if item is None:
            rows.append({"case": case, "excluded": "tokenization"})
            continue
        before, after, suffix, _, candidates, _ = item
        base, donor = exp.prefill(before), exp.prefill(after)
        clean, untreated = record_reads(exp, deepcopy(base), suffix, candidates)
        edited, treated = record_reads(exp, exp.transplant(base, donor, [[SOURCE]]), suffix, candidates)
        effects = []
        for positions in [(i,) for i in range(len(suffix))] + [tuple(range(len(suffix)))]:
            restored, rescued = record_reads(
                exp, exp.transplant(base, donor, [[SOURCE]]), suffix, candidates, untreated, positions,
            )
            sham, _ = record_reads(exp, deepcopy(base), suffix, candidates, untreated, positions)
            if sham != clean:
                raise ValueError("Clean read restoration changed the no-edit control.")
            effects.append({
                "restored_positions": positions, "restored_margin": restored,
                "destination_change": {
                    f"{layer}:{head}": (treated[layer, head] - rescued[layer, head]).norm(dim=-1).tolist()
                    for layer, head in DESTINATIONS
                },
                "destination_distance_to_clean": {
                    f"{layer}:{head}": (untreated[layer, head] - rescued[layer, head]).norm(dim=-1).tolist()
                    for layer, head in DESTINATIONS
                },
            })
        rows.append({
            "case": case, "query_tokens": [exp.tokenizer.decode([t]) for t in suffix], "clean": clean,
            "source_edit": edited, "restorations": effects,
        })
        print("path test", case[:2], flush=True)
    return {"checkpoint": args.checkpoint.name, "source": SOURCE, "destinations": DESTINATIONS, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf8")
