"""Block a rank-one Gated DeltaNet write while preserving the read on that token."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import torch

from trace_qwen_memory_edit import Experiment


def remove_write(exp, position, tokens, heads, rescue=False):
    # Run the normal delta kernel for this token, keeping its contemporaneous
    # read. For the selected heads, persist only the decay term of the old
    # matrix. An immediate rescue reinstates the actual newly computed matrix.
    modules = defaultdict(list)
    for layer, head in heads:
        modules[layer].append(head)
    originals = {}
    increments = {}

    def without_increment(layer, kernel):
        def replacement(query, key, value, *args, **kwargs):
            output, updated = kernel(query, key, value, *args, **kwargs)
            old = kwargs["initial_state"]
            g = kwargs["g"]
            if old is None or updated is None or g.shape[1] != 1:
                raise ValueError("Write deletion expects one token with an initialized cache.")
            indices = modules[layer]
            decayed = old[:, indices].float() * g[:, 0, indices].float().exp()[..., None, None]
            saved = updated[:, indices].clone()
            increments[layer] = (saved.float() - decayed).flatten(2).norm(dim=-1)[0].tolist()
            updated[:, indices] = decayed.to(updated.dtype)
            if rescue:
                updated[:, indices] = saved
            return output, updated
        return replacement

    cache = exp.prefill(tokens[:position])
    try:
        for layer in modules:
            block = exp.layers[layer].linear_attn
            originals[layer] = block.recurrent_gated_delta_rule
            block.recurrent_gated_delta_rule = without_increment(layer, originals[layer])
        cache = exp.step([[tokens[position]]], cache).past_key_values
    finally:
        for layer, kernel in originals.items():
            exp.layers[layer].linear_attn.recurrent_gated_delta_rule = kernel
    return cache, increments


def rank_subject_writes(exp, position, tokens, continuation, candidates, heads):
    by_layer = defaultdict(list)
    for row, (layer, head) in enumerate(heads, start=1):
        by_layer[layer].append((row, head))
    kernels = {}
    count = len(heads) + 1

    def without_increment(indices, kernel):
        def replacement(query, key, value, *args, **kwargs):
            output, updated = kernel(query, key, value, *args, **kwargs)
            for row, head in indices:
                old = kwargs["initial_state"][row, head].float()
                decay = kwargs["g"][row, 0, head].float().exp()
                updated[row, head] = (old * decay).to(updated.dtype)
            return output, updated
        return replacement

    cache = exp.repeat_cache(exp.prefill(tokens[:position]), count)
    try:
        for layer, indices in by_layer.items():
            block = exp.layers[layer].linear_attn
            kernels[layer] = block.recurrent_gated_delta_rule
            block.recurrent_gated_delta_rule = without_increment(indices, kernels[layer])
        cache = exp.step([[tokens[position]]] * count, cache).past_key_values
    finally:
        for layer, kernel in kernels.items():
            exp.layers[layer].linear_attn.recurrent_gated_delta_rule = kernel
    clean, *edited = exp.margin(exp.replay(continuation, cache, count), candidates)
    return [score - clean for score in edited]


@torch.inference_mode()
def run(args):
    frozen = json.loads(args.intervention.read_text(encoding="utf-8"))
    exp = Experiment(args.checkpoint, args.device)
    if frozen["checkpoint"] != args.checkpoint.name:
        raise ValueError("The write test must use the checkpoint that produced the frozen edit.")
    heads = frozen["selected_heads"]
    random_heads = frozen["matched_random_heads"]
    cases = []
    for entry in frozen["transfer"][:args.cases]:
        case = entry["case"]
        before, after, fact, recall, candidates, exact = exp.prepare(case)
        diffs = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        if len(diffs) != 1 or diffs[0] < 2:
            continue
        position = diffs[0]
        arms = {}
        for name, where, group, rescue in (
            ("clean", position, [], False),
            ("block_subject", position, heads, False),
            ("block_matched_heads", position, random_heads, False),
            ("block_prior_token", position - 1, heads, False),
            ("rescue_subject", position, heads, True),
        ):
            # Use the same segmented execution as the clean arm when deleting
            # the prior token so differences only arise from the intervention.
            if where == position - 1:
                cache, increments = remove_write(exp, where, before, group, rescue)
                cache = exp.step([[before[position]]], cache).past_key_values
            else:
                cache, increments = remove_write(exp, position, before, group, rescue)
            score = exp.margin(exp.replay(before[position + 1:] + fact, deepcopy(cache)), candidates)[0]
            code = exp.generate_exact(before[position + 1:] + recall, cache, exact)
            arms[name] = {"fact_margin": score, "recall": code, "increment_norms": increments}
        # Fused prefill and sequential decode can differ on the prior-token control.
        prior_clean, _ = remove_write(exp, position - 1, before, [], False)
        prior_clean = exp.step([[before[position]]], prior_clean).past_key_values
        arms["prior_token_clean_margin"] = exp.margin(exp.replay(before[position + 1:] + fact, prior_clean), candidates)[0]
        if any(arms["clean"][k] != arms["rescue_subject"][k] for k in ("fact_margin", "recall")):
            raise ValueError("Restoring the removed write did not reproduce the clean result.")
        result = {"case": case, "subject_position": position, "arms": arms}
        if args.head_scan:
            result["subject_write_effects"] = rank_subject_writes(
                exp, position, before, before[position + 1:] + fact, candidates, heads + random_heads,
            )
        cases.append(result)
        print("write localization", case[:2], flush=True)
    if not cases:
        raise ValueError("No matched one-token subjects")
    return {"checkpoint": frozen["checkpoint"], "edited_heads": heads, "matched_heads": random_heads, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("intervention", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--head-scan", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf-8")
