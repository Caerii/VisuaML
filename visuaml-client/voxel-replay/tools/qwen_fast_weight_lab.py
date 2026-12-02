"""Audit realized Qwen memory and test protected rank-one interventions."""
import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers

from fast_weight_math import contributions, effective_queries, protected_edit, update
from qwen_memory_cases import FACT_SUFFIX, RECALL_SUFFIX, directional, other_code, prefix
from trace_qwen_memory_edit import Experiment


FROZEN_HEADS = ((20, 4), (16, 4), (17, 12), (20, 15), (21, 12), (14, 0),
                (14, 5), (2, 5), (4, 2), (22, 12), (0, 9), (1, 6))
ANCHORS = (("Germany", "Austria", " Berlin", " Vienna"),
           ("Greece", "Egypt", " Athens", " Cairo"))
CONFIRMATION = (("Denmark", "Hungary", " Copenhagen", " Budapest"),
                ("Chile", "Colombia", " Santiago", " Bogotá"),
                ("Latvia", "Estonia", " Riga", " Tallinn"),
                ("Kenya", "Peru", " Nairobi", " Lima"),
                ("Indonesia", "Thailand", " Jakarta", " Bangkok"),
                ("Algeria", "Tunisia", " Algiers", " Tunis"),
                ("Serbia", "Croatia", " Belgrade", " Zagreb"),
                ("Cuba", "Jamaica", " Havana", " Kingston"))
AUDIT_TEXT = (
    "At dawn, the red notebook was left beside the tall window.",
    "An old rule allowed Maya to sign deliveries. The revised rule names Leo. A delivery on Friday is governed by the revised rule. The person who signs is",
    "In the archive the delivery code is red moon. " * 4 +
    "A second clerk copied blue star and wrote it under a different heading. The original delivery code is",
)


def array(tensor):
    return tensor.detach().float().cpu().numpy().astype(np.float64)


@contextmanager
def recorder(exp, heads):
    tape = {head: [] for head in heads}
    by_layer = {i: [head for head in heads if head[0] == i] for i, _ in heads}

    def capture(kernel, selected, module):
        def wrapped(query, key, value, **kwargs):
            output, state = kernel(query, key, value, **kwargs)
            # Normalize independently using native input dtype before the FP32 state arithmetic.
            def normalize(x):
                return (x * ((x * x).sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
                        if kwargs["use_qk_l2norm_in_kernel"] else x)
            q, k = normalize(query), normalize(key)
            for layer, head in selected:
                tape[layer, head].append({
                    "query": array(q[0, 0, head]) / np.sqrt(q.shape[-1]),
                    "key": array(k[0, 0, head]), "value": array(value[0, 0, head]),
                    "retention": float(kwargs["g"][0, 0, head].float().exp().item()),
                    "strength": float(kwargs["beta"][0, 0, head].item()),
                    "pre": array(kwargs["initial_state"][0, head]),
                    "post": array(state[0, head]), "read": array(output[0, 0, head]),
                })
            return output, state
        return wrapped

    with ExitStack() as cleanup:
        for i, selected in by_layer.items():
            module = exp.layers[i].linear_attn
            original = module.recurrent_gated_delta_rule
            cleanup.callback(setattr, module, "recurrent_gated_delta_rule", original)
            module.recurrent_gated_delta_rule = capture(original, selected, module)
        yield tape


def trace(exp, base, suffix, heads):
    with recorder(exp, heads) as tape:
        exp.replay(suffix, deepcopy(base))
    return tape


def operands(rows):
    return tuple(np.asarray([r[name] for r in rows])
                 for name in ("key", "value", "retention", "strength", "query"))


def audit(exp, payload, raw):
    heads = FROZEN_HEADS[:3] + ((0, 0), (22, 14))
    receipts = []
    for run, sentence in enumerate(AUDIT_TEXT):
        tokens = exp.ids(sentence)
        tape = trace(exp, exp.prefill(tokens[:4]), tokens[4:], heads)
        for (layer, head), rows in tape.items():
            keys, values, decay, beta, queries = operands(rows)
            initial = rows[0]["pre"]
            predictions = [update(r["pre"], k, v, a, b) for r, k, v, a, b in zip(rows, keys, values, decay, beta)]
            update_error = max(float(np.max(np.abs(p - r["post"]))) for p, r in zip(predictions, rows))
            typed_reads = torch.tensor(np.asarray([q @ p for q, p in zip(queries, predictions)]))
            reads = typed_reads.to(torch.bfloat16).float().numpy()
            read_error = float(np.max(np.abs(reads - np.asarray([r["read"] for r in rows]))))
            fixed_initial, writes = contributions(initial, keys, values, decay, beta, queries[-1])
            last = rows[-1]["post"]
            final_read_error = float(np.linalg.norm(fixed_initial + writes.sum(0) - queries[-1] @ last))
            address = effective_queries(keys, decay, beta, queries)[-1]
            interference = np.abs(keys @ address)
            realized = np.linalg.norm(writes, axis=1)
            local = np.linalg.norm(beta[:, None] * values, axis=1)
            # Rank the contribution strengths with an overlap-only and magnitude-only baseline.
            width = min(5, len(rows))
            top = set(np.argsort(realized)[-width:])
            rank_hits = lambda score: len(top & set(np.argsort(score)[-width:]))
            singular = np.linalg.svd(last, compute_uv=False)
            probs = singular / np.sum(singular)
            model_dtype = str(exp.model.dtype)
            receipts.append({
                "run": run, "tokens": len(tokens), "steps": len(rows), "layer": layer, "head": head,
                "update_max_abs": update_error, "read_max_abs_bfloat16": read_error,
                "unrolled_read_l2": final_read_error, "effective_rank": float(np.exp(-sum(probs[probs > 0] * np.log(probs[probs > 0])))),
                "top_write_overlap": rank_hits(interference), "top_write_magnitude": rank_hits(local),
                "top_write_recency": rank_hits(np.arange(len(rows))), "top_write_count": width,
                "dtype": model_dtype,
            })
            name = f"audit{run}_l{layer}h{head}"
            for field in rows[0]:
                raw[name + "_" + field] = np.asarray([r[field] for r in rows], dtype=np.float32)
    payload["audit"] = receipts


def rank_one_arms(exp, case, rng):
    a, b, old, new, code = case
    donor_code = other_code(code)
    item = exp.prepare(case, donor_code=donor_code)
    if item is None:
        return {"case": case, "excluded": "tokenization"}
    before, after, fact, recall, candidates, expected_code = item
    base, donor = exp.prefill(before), exp.prefill(after)
    # Include the code steps after the first prediction. All protected
    # addresses come from the untouched recipient's teacher-forced branch.
    recall = recall + expected_code[:-1]
    target = trace(exp, base, fact, FROZEN_HEADS)
    protected_tape = trace(exp, base, recall, FROZEN_HEADS)
    arms = {name: deepcopy(base) for name in ("whole", "unprotected", "protected", "same_norm_random")}
    local = []
    intended = {}
    for i, h in FROZEN_HEADS:
        native = exp.state(base, i)[0, h]
        patch = array(exp.state(donor, i)[0, h]) - array(native)
        keys, _, decay, beta, q = operands(target[i, h])
        anchored = effective_queries(keys, decay, beta, q)[-1]
        keys, _, decay, beta, q = operands(protected_tape[i, h])
        guards = effective_queries(keys, decay, beta, q)
        desired = anchored @ patch
        free = protected_edit(anchored, desired, np.empty((0, len(anchored))))
        constrained = protected_edit(anchored, desired, guards)
        if constrained.matrix is None or free.matrix is None:
            return {"case": case, "excluded": "infeasible"}
        # Random rank-one matrix matched to the constrained edit's dose.
        left, right = rng.normal(size=patch.shape[0]), rng.normal(size=patch.shape[1])
        random_update = np.outer(left / np.linalg.norm(left), right / np.linalg.norm(right))
        edits = {
            "whole": patch, "unprotected": free.matrix, "protected": constrained.matrix,
            "same_norm_random": random_update * np.linalg.norm(constrained.matrix),
        }
        head_receipt = {"layer": i, "head": h, "address_fraction": constrained.address_fraction,
                        "protected_rank": constrained.protected_rank, "desired_read_norm": float(np.linalg.norm(desired)),
                        "exact_solver_error": constrained.target_error, "exact_guard_error": constrained.protection_error}
        head_receipt["arms"] = {}
        for name, edit in edits.items():
            dest = exp.state(arms[name], i)[0, h]
            dest.copy_(native + torch.as_tensor(edit, dtype=native.dtype, device=native.device))
            realized = array(dest) - array(native)
            head_receipt["arms"][name] = {
                "state_delta_norm": float(np.linalg.norm(realized)),
                "target_read_error_frozen": float(np.linalg.norm(anchored @ realized - desired)),
                "guard_l2_frozen": float(np.linalg.norm(guards @ realized)),
            }
        local.append(head_receipt)
        intended[i, h] = desired

    arms["clean"] = base
    results = {}
    for name, cache in arms.items():
        fact_out = exp.replay(fact, deepcopy(cache))
        city_token = candidates[0] if name == "clean" else candidates[1]
        city = exp.generate_exact(fact, deepcopy(cache), [city_token])
        code = exp.generate_exact(exp.ids(RECALL_SUFFIX), deepcopy(cache), expected_code)
        results[name] = {"city": city, "code": code, "margin": exp.margin(fact_out, candidates)[0]}
        if name != "clean":
            target_actual = trace(exp, cache, fact, FROZEN_HEADS)
            guard_actual = trace(exp, cache, recall, FROZEN_HEADS)
            for row in local:
                head = row["layer"], row["head"]
                actual_change = target_actual[head][-1]["read"] - target[head][-1]["read"]
                guard_change = np.asarray([r["read"] for r in guard_actual[head]]) - np.asarray([r["read"] for r in protected_tape[head]])
                row["arms"][name].update(
                    target_read_error_native=float(np.linalg.norm(actual_change - intended[head])),
                    guard_l2_native=float(np.linalg.norm(guard_change)),
                )
    return {"case": case, "donor_code": donor_code, "arms": results, "head_metrics": local}


@torch.inference_mode()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    payload = {
        "checkpoint": args.checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
        "device": str(exp.device), "gpu": torch.cuda.get_device_name(exp.device) if exp.device.type == "cuda" else None,
        "frozen_heads": FROZEN_HEADS, "confirmation_pairs": CONFIRMATION, "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(__file__).with_name("fast_weight_math.py"))
        },
    }
    raw = {}
    audit(exp, payload, raw)
    np.savez_compressed(args.output.with_suffix(".npz"), **raw)
    print("Native reconstruction finished", flush=True)
    rng = np.random.default_rng(64521)
    for name, pairs in (("anchors", ANCHORS), ("confirmation", CONFIRMATION)):
        payload[name] = []
        for case in directional(pairs):
            result = rank_one_arms(exp, case, rng)
            payload[name].append(result)
            print(name, case[:2], result.get("excluded", "measured"), flush=True)
            args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
