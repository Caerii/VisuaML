"""Recheck the original Chile result at two matched native cache doses."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen_answer_free_edits import FIT, HELD, contains_answer, fit, placement
from bench_qwen_matched_cache_placement import greedy_batch, norm_matched_cache
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, FIXTURES, cache_delta, context, unchanged
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_attention import readouts
from trace_qwen_memory_edit import Experiment


DOSES = (14., 20.)


def run(checkpoint, footprint, device):
    torch.set_num_threads(1)
    fixture = next(f for f in FIXTURES if f[0] == "Chile")
    raw = footprint.read_bytes()
    source = json.loads(raw)
    tokenizer = sha256((checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (source["checkpoint"], source["tokenizer_sha256"]) != (checkpoint.name, tokenizer):
        raise ValueError("Checkpoint or tokenizer changed.")
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                                 for r in source["selected_before_pruning"]))
    exp = Experiment(checkpoint, device)
    exp.model.requires_grad_(False)
    case, old_ids = context(exp, fixture, *CONTEXTS[0][1:])
    with torch.no_grad():
        base, rebuilt = (exp.prefill(tokens) for tokens in case[1])
    if not unchanged(readouts(exp, base, case), old_ids):
        raise ValueError("The original Chile prompt no longer passes eligibility.")
    caches = [base, rebuilt]
    arms = {"clean": {"held_out": []}, "rebuilt": {"held_out": []}}
    fitted = {}
    placements = {name: placement(case, name == "recent") for name in ("notebook", "recent")}
    for name, placed in placements.items():
        point, fitted[name] = fit(exp, base, records, [placed, with_delay(placed, exp.ids(FIT))])
        for dose in DOSES:
            candidate, realized = norm_matched_cache(exp, base, records, placed, point, dose)
            caches.append(candidate)
            arms[f"{name}.{dose:g}"] = {"held_out": [], "realized_dose": realized}
            if name == "recent" and dose == max(DOSES):
                # Preserve each component's actual BF16 entries from the joint patch.
                for field in ("keys", "values"):
                    ablated = exp.repeat_cache(base, 1)
                    for site in records:
                        if site.fields != (field,):
                            continue
                        index = (0, site.head, placed[-1][site.region].start)
                        getattr(ablated.layers[site.layer], field)[index].copy_(
                            getattr(candidate.layers[site.layer], field)[index])
                    caches.append(ablated)
                    component_dose = float(cache_delta(base, ablated, records, placed[-1]).norm().item())
                    arms[f"recent.{dose:g}.{field}_only"] = {
                        "held_out": [], "realized_dose": component_dose}
        print(name, "learned norm", fitted[name]["dose"], flush=True)
    for text in HELD:
        suffix = exp.ids(text)
        if contains_answer(exp, suffix, case[2][1]):
            raise ValueError("A held-out string contains the replacement.")
        for arm, result in zip(arms.values(), greedy_batch(exp, caches, suffix, case), strict=True):
            arm["held_out"].append(result)
    return {"checkpoint": checkpoint.name, "footprint_sha256": sha256(raw).hexdigest(),
            "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "fit": FIT, "held_out": HELD, "case": fixture, "dose": DOSES,
            "optimizer": fitted, "arms": arms}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint, a.footprint, a.device), indent=2,
                                   allow_nan=False) + "\n", encoding="utf8")
