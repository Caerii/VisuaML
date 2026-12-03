"""Test whether a discovered band reduces the minimum verified attention dose."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_crossed_answer import greedy_reads
from bench_qwen35_boundary_bands import BATCH, correctness, partitions, read, replace_states
from bench_qwen_transfer_gate import basis, condition, patch
from qualify_qwen_recall_wordings import CANDIDATES
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK
from summarize_qwen35_boundary_bands import transfer_summary
from trace_qwen_memory_edit import Experiment


CASES = (
    ("Chile", "silver lamp", "black plate", "pink bell"),
    ("Denmark", "red mug", "white scarf", "green glove"),
    ("Egypt", "green book", "blue key", "silver fork"),
    ("Iceland", "brown spoon", "yellow cup", "black box"),
    ("Ireland", "orange plate", "pink candle", "gray lamp"),
    ("Morocco", "white bag", "gold ring", "blue hat"),
    ("Portugal", "purple bowl", "black glove", "yellow kite"),
    ("Sweden", "blue cup", "red book", "white stone"),
)
DOSES = (.5, .625, .75, .875, 1.)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    prior = args.discovery.read_bytes()
    selection = transfer_summary([json.loads(prior)])
    band = selection["selected"]
    if band is None:
        raise ValueError("The frozen discovery cohort has no eligible band.")
    exp = Experiment(args.checkpoint, args.device)
    bands = partitions(exp.recurrent)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    grid = [(dose, restored) for dose in DOSES for restored in (False, True)]
    results = []
    for entity, old, new, archive in CASES:
        case = condition(exp, wordings, entity, old, new, archive)
        row = {"entity": entity, "old": old, "new": new, "archive": archive}
        results.append(row)
        if case is None:
            row["excluded"] = "token alignment"
            continue
        base, donor = (exp.prefill(ids) for ids in case["prefixes"])
        old_reads = greedy_reads(exp, base, case, case["old"])
        new_reads = greedy_reads(exp, donor, case, case["new"])
        row.update(controls={"old": old_reads, "new": new_reads},
                   canonical_qualified=correctness(old_reads) and correctness(new_reads),
                   audit_qualified=correctness(old_reads, audit=True) and correctness(new_reads, audit=True))
        if not row["canonical_qualified"]:
            print(entity, "excluded", flush=True)
            continue
        original, left, right, direction, cap = basis((base, donor), layers, case["window"])
        matrix = left @ direction @ right
        sources = {"new": {index: donor.layers[index].recurrent_states[0] for index in bands[band]}}
        energy = [(sources["new"][index].float() - base.layers[index].recurrent_states[0].float()).square().sum()
                  for index in bands[band]]
        row.update(norm_cap=cap, recurrent_displacement=float(torch.stack(energy).sum().sqrt()), observations=[])
        old_ids, _ = case["old"]
        new_ids, archive_ids = case["new"]
        labels = [old_ids[0], new_ids[0]]
        for start in range(0, len(grid), BATCH):
            group = grid[start:start + BATCH]
            lanes = group + [grid[0]] * (BATCH - len(group))
            cache = patch(exp, base, original, layers, case["window"], [dose * cap * matrix for dose, _ in lanes])
            replace_states(cache, sources, [(True, "new", (band,) if restore else ()) for _, restore in lanes], bands)
            reads = {name: read(exp, cue, cache, BATCH, new_ids if name.endswith("target") else archive_ids,
                                labels, False) for name, cue in case["cues"].items()}
            for index, (dose, restored) in enumerate(group):
                emitted = {name: results[index] for name, results in reads.items()}
                row["observations"].append({"dose": dose, "restored": restored, "reads": emitted,
                                            "joint": correctness(emitted), "four_cue": correctness(emitted, audit=True)})
        print(entity, row["audit_qualified"], flush=True)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device), "torch": torch.__version__,
            "transformers": transformers.__version__, "band": band, "layers": bands[band], "doses": DOSES,
            "discovery_sha256": sha256(prior).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "discovery", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
