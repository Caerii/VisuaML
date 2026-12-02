"""Intervene on individual recurrent read activations during a frozen Qwen edit."""
import argparse
from copy import deepcopy
from collections import defaultdict
import json
from pathlib import Path

import torch

from qwen_memory_cases import other_code
from trace_qwen_memory_edit import Experiment


def reads(exp, base, donor, suffix, candidates, writers, targets):
    # One row keeps all edited reads. The other rows restore the named read
    # head to its clean value at every query token.
    n = 1 + len(targets)
    layer_heads = defaultdict(list)
    for row, (layer, head) in enumerate(targets, start=1):
        layer_heads[layer].append((row, head))
    clean = defaultdict(list)
    hooks = []

    def capture(layer):
        def hook(module, args):
            clean[layer].append(args[0].clone())
        return hook

    def intervene(layer, entries):
        step = 0
        def hook(module, args):
            nonlocal step
            tensor = args[0].clone()
            for row, head in entries:
                span = slice(head * exp.head_width, (head + 1) * exp.head_width)
                tensor[row, :, span] = clean[layer][step][row, :, span]
            step += 1
            return (tensor, *args[1:])
        return hook

    try:
        for layer in layer_heads:
            layer_module = exp.layers[layer].linear_attn.out_proj
            hooks.append(layer_module.register_forward_pre_hook(capture(layer)))
        control = exp.margin(exp.replay(suffix, exp.repeat_cache(base, n), n), candidates)
    finally:
        for hook in hooks:
            hook.remove()
    hooks = []
    try:
        for layer, entries in layer_heads.items():
            layer_module = exp.layers[layer].linear_attn.out_proj
            hooks.append(layer_module.register_forward_pre_hook(intervene(layer, entries)))
        result = exp.margin(
            exp.replay(suffix, exp.transplant(base, donor, [writers] * n), n), candidates,
        )
    finally:
        for hook in hooks:
            hook.remove()
    return {
        "clean_margin": control[0],
        "edited_margin": result[0],
        "reader_effects": [result[0] - result[row] for row in range(1, n)],
    }


@torch.inference_mode()
def run(args):
    frozen = json.loads(args.intervention.read_text(encoding="utf-8"))
    exp = Experiment(args.checkpoint, args.device)
    if frozen["checkpoint"] != args.checkpoint.name:
        raise ValueError("The read test must use the checkpoint that produced the frozen edit.")
    writers = frozen["selected_heads"]
    targets = frozen["heads"] if args.all_heads else writers + frozen["matched_random_heads"]
    effects = []
    for row in frozen["transfer"][:args.cases]:
        case = row["case"]
        before, after, suffix, _, candidates, _ = exp.prepare(case)
        base, donor = exp.prefill(before), exp.prefill(after)
        results = [
            reads(exp, base, donor, suffix, candidates, writers, targets[start:start + 24])
            for start in range(0, len(targets), 24)
        ]
        result = {
            "clean_margin": results[0]["clean_margin"],
            "edited_margin": results[0]["edited_margin"],
            "reader_effects": [effect for group in results for effect in group["reader_effects"]],
        }
        city_alias = {"Mexico": " Mexico City", "Argentina": " Buenos Aires", "Brazil": " Brasília"}
        source_text = city_alias.get(case[0], case[2])
        target_text = city_alias.get(case[1], case[3])
        fact_audit = {}
        for name, text, group in (
            ("clean", source_text, []), ("selected", target_text, writers),
            ("matched_random", target_text, frozen["matched_random_heads"]),
        ):
            cache = exp.transplant(base, donor, [group])
            fact_audit[name] = exp.generate_exact(suffix, cache, exp.ids(text))
        alternate = exp.prepare(case, donor_code=other_code(case[4]))
        separate = None
        if alternate is not None:
            before_alt, after_alt, fact, recall, alt_candidates, exact = alternate
            base, donor = exp.prefill(before_alt), exp.prefill(after_alt)
            all_heads = frozen["heads"]
            separate = {}
            for name, group in (
                ("clean", []), ("selected", writers), ("matched_random", frozen["matched_random_heads"]),
                ("all_recurrent", all_heads),
            ):
                cache = exp.transplant(base, donor, [group])
                separate[name] = {
                    "city": exp.generate_exact(fact, exp.transplant(base, donor, [group]),
                                               exp.ids(source_text if name == "clean" else target_text)),
                    "recall": exp.generate_exact(recall, cache, exact),
                }
            separate["full_donor"] = {
                "city": exp.generate_exact(fact, deepcopy(donor), exp.ids(target_text)),
                "recall": exp.generate_exact(recall, deepcopy(donor), exact),
            }
        effects.append({"case": case, "full_city": fact_audit, "different_donor_code": separate, **result})
        print("reader localization", case[:2], flush=True)
    return {"checkpoint": frozen["checkpoint"], "edited_heads": writers, "candidate_readers": targets, "effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("intervention", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--all-heads", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf-8")
