"""Test downstream read restoration, combinations and rescue at fixed times."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path

import torch

from qwen_donor_free_memory import Problem, Request, fixtures
from qwen_memory_cases import other_code
from trace_qwen_memory_edit import Experiment


SOURCE = (16, 4)
READERS = ((17, 12), (20, 4))
SHAM = (20, 3)


def requests(count):
    originals = tuple(fixtures())[:count]
    yield from (("factual", request) for request in originals)
    recall = "\nNotebook code:"
    for request in originals[:4]:
        changed_code = other_code(request.code)
        yield "code_recall", Request(
            request.id + "-recall", request.prompt,
            request.prompt.replace(f"Notebook code: {request.code}.", f"Notebook code: {changed_code}.", 1),
            ((recall, " " + request.code.split()[0], " " + changed_code.split()[0]),), request.code,
        )


def measure(exp, cache, suffix, tokens, reset):
    captured = {}
    groups = defaultdict(list)
    for spot in (SOURCE, *READERS, SHAM):
        groups[spot[0]].append(spot)
    width = exp.head_width

    def hook(heads):
        t = 0

        def operation(module, args):
            nonlocal t
            vector = args[0]
            recorded = {}
            for key in heads:
                region = slice(key[1] * width, (key[1] + 1) * width)
                recorded[key] = vector[0, 0, region].clone()
            for key, value in recorded.items():
                captured[t, key] = value
                if (t, key) in reset:
                    vector = vector.clone()
                    start = key[1] * width
                    vector[0, 0, start:start + width] = reset[t, key]
            t += 1
            return (vector, *args[1:])
        return operation

    with ExitStack() as stack:
        for layer, heads in groups.items():
            stack.callback(exp.layers[layer].linear_attn.out_proj.register_forward_pre_hook(hook(heads)).remove)
        score = exp.margin(exp.replay(suffix, cache), list(tokens))[0]
    return score, captured


@torch.no_grad()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    for family, request in requests(args.cases):
        try:
            p = Problem(exp, request)
        except ValueError as exc:
            rows.append({"case": request.id, "family": family, "excluded": str(exc)})
            continue
        suffix, old, target = p.targets[0]
        donor_tokens = exp.ids(request.oracle_prompt)
        if len(donor_tokens) != len(p.prefix) or exp.ids(request.oracle_prompt + request.outputs[0][0]) != donor_tokens + suffix:
            rows.append({"case": request.id, "family": family, "excluded": "donor_tokenization"})
            continue
        donor = exp.prefill(donor_tokens)
        base, clean = measure(exp, deepcopy(p.base), suffix, (old, target), {})
        edited, altered = measure(exp, exp.transplant(p.base, donor, [[SOURCE]]), suffix, (old, target), {})
        final = len(suffix) - 1
        factor = {}
        for t in (max(0, final - 1), final):
            for i, group in enumerate(((READERS[0],), (READERS[1],), READERS, (SHAM,), (SOURCE,))):
                reset = {(t, h): clean[t, h] for h in group}
                value, _ = measure(exp, exp.transplant(p.base, donor, [[SOURCE]]), suffix, (old, target), reset)
                factor[f"{t}:{i}"] = value
        clean_sham, _ = measure(exp, deepcopy(p.base), suffix, (old, target),
                                {(final, h): clean[final, h] for h in READERS})
        replay_identity, _ = measure(exp, exp.transplant(p.base, donor, [[SOURCE]]), suffix, (old, target),
                                     {(final, h): altered[final, h] for h in READERS})
        if clean_sham != base or replay_identity != edited:
            raise ValueError("Causal replay identity failed.")
        earlier = final - 1
        early_restore = {(earlier, h): clean[earlier, h] for h in READERS}
        late_edited_reads = {(final, h): altered[final, h] for h in READERS}
        early_only, _ = measure(exp, exp.transplant(p.base, donor, [[SOURCE]]), suffix,
                                (old, target), early_restore)
        recovered, _ = measure(exp, exp.transplant(p.base, donor, [[SOURCE]]), suffix,
                               (old, target), early_restore | late_edited_reads)
        sufficient, _ = measure(exp, deepcopy(p.base), suffix, (old, target), late_edited_reads)
        rows.append({
            "case": request.id, "family": family, "baseline": base, "source_edit": edited,
            "ends_at": final, "restore_arms": factor, "clean_sham": clean_sham,
            "edited_replay_identity": replay_identity, "early_joint_restore": early_only,
            "early_restore_with_late_rescue": recovered, "clean_with_edited_late_reads": sufficient,
            "final_joint_interaction": factor[f"{final}:2"] - factor[f"{final}:0"] - factor[f"{final}:1"] + edited,
        })
        print("mediation", request.id, flush=True)
    return {"checkpoint": args.checkpoint.name, "source": SOURCE, "readers": READERS, "sham": SHAM, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cases", type=int, default=5)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf-8")
