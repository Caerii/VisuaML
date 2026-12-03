"""Rank persistent cache edits against complete greedy target and guard answers."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from transformers.models.gpt2 import modeling_gpt2
from transformers.models.qwen3_5 import modeling_qwen3_5

from bench_attention_key_value_interaction import NativeGPT, PROMPTS, as_numpy, candidate_slots
from bench_qwen_matched_cache_placement import greedy_batch
from qwen_attention_code_edit import prepare
from qwen_donor_free_attention import readouts
from qwen_donor_free_memory import clone_graph, margin
from qwen_reversible_attention import DISTRACTOR
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.attention_interaction import fixed_query_components, relocate_probability
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


DOSES = ((.5, .25), (2., 1.), (3.5, 1.75))
POLICIES = ("first", "instant", "additive", "trajectory")
NOTEBOOK_CASES = (("Switzerland", "copper bell", "satin glove"),
                  ("Serbia", "amber vase", "wooden wheel"))


@contextmanager
def trajectory_tape(module, selected):
    """Inject zero-valued leaves without detaching the native history."""
    records = []
    original = module.eager_attention_forward

    def recording(attention, q, k, v, mask, *args, **kwargs):
        read, p = original(attention, q, k, v, mask, *args, **kwargs)
        if attention is not selected:
            return read, p
        leaf = torch.zeros_like(read, requires_grad=True)
        records.append((leaf, q.detach(), k.detach(), v.detach(), float(kwargs["scaling"])))
        return read + leaf, p

    module.eager_attention_forward = recording
    try:
        yield records
    finally:
        module.eager_attention_forward = original


def branch(exp, module, watched, base, cue, labels):
    cache = exp.repeat_cache(base, 1)
    scores = []
    with torch.enable_grad(), trajectory_tape(module, watched) as records:
        for i, token in enumerate(cue + labels[:-1]):
            out = exp.step([[token]], cache)
            cache = clone_graph(out.past_key_values)
            if i >= len(cue) - 1:
                n = i - len(cue) + 1
                scores.append(margin(out.logits, labels[n])[0])
        leaves = [row[0] for row in records]
        grad = []
        for i, score in enumerate(scores):
            t = len(cue) - 1 + i
            causal_leaves = leaves[:t+1]
            grads = torch.autograd.grad(score, causal_leaves, retain_graph=i+1 < len(scores), allow_unused=True)
            grad.append([as_numpy((g if g is not None else torch.zeros_like(leaf))[0, 0])
                         for g, leaf in zip(grads, causal_leaves, strict=True)])
        tape = [(as_numpy(q[0, :, 0]), as_numpy(k[0]), as_numpy(v[0]), scale)
                for _, q, k, v, scale in records]
        return tape, grad, [float(s.detach()) for s in scores]


@torch.no_grad()
def decode(exp, cache, tokens, n=2, alternate=False):
    result = exp.replay(tokens, exp.repeat_cache(cache, 1))
    predicted = []
    for i in range(n):
        scores = result.logits[0, -1].float()
        token = int(scores.argmax())
        if not i and alternate:
            rivals = scores.clone()
            rivals[token] = -torch.inf
            token = int(rivals.argmax())
        predicted.append(token)
        if i+1 < n:
            result = exp.step([[token]], result.past_key_values)
    return predicted


@torch.no_grad()
def candidate(exp, base, layer, kv, slot, dk, dv):
    copy = exp.repeat_cache(base, 1)
    deltas = []
    for field, delta in (("keys", dk), ("values", dv)):
        native = getattr(copy.layers[layer], field)[0, kv, slot]
        previous = native.clone()
        native.copy_((native.float() + torch.as_tensor(delta, device=native.device,
                                                       dtype=torch.float32)).to(native.dtype))
        deltas.append(as_numpy(native) - as_numpy(previous))
    return copy, deltas


def head_terms(row, affected, kv, slot, key_delta, value_delta):
    q, k, v, scale = row
    q = q[affected]
    scores = scale * (q @ k[kv].T)
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    shift = scale * (q @ key_delta)
    dv = np.zeros_like(v[kv])
    dv[slot] = value_delta
    terms = [fixed_query_components(p, relocate_probability(p, slot, d), v[kv], dv)
             for p, d in zip(probabilities, shift, strict=True)]
    return np.array(terms).transpose(1, 0, 2)


def forecast(branches, affected, kv, slot, kd, vd):
    predictions = {f: [] for f in ("instant", "trajectory", "additive")}
    for tape, grads, scores in branches:
        effects = [head_terms(row, affected, kv, slot, kd, vd) for row in tape]
        for derivative, score in zip(grads, scores, strict=True):
            terms = np.array([(adj[affected][None, :, :] * change).sum(axis=(1, 2))
                              for adj, change in zip(derivative, effects[:len(derivative)], strict=True)])
            predictions["instant"].append(float(score + terms[-1].sum()))
            predictions["trajectory"].append(float(score + terms.sum()))
            predictions["additive"].append(float(score + terms[:, :2].sum()))
    return predictions


def shortlist(candidates, policy):
    def rank(entry):
        values = entry["predictions"]["instant" if policy == "first" else policy]
        if policy == "first":
            return (values[0],)
        target, guards = values[:2], values[2:]
        if min(guards) > 0:
            return (1, min(target), min(guards))
        return (0, min(guards), min(target))

    return sorted(range(len(candidates)), key=lambda i: rank(candidates[i]), reverse=True)[:2]


def measure(exp, module, watched, base, case, use_slots):
    read_targets = (case[2][1], case[2][0], case[3])
    branches = [branch(exp, module, watched, base, cue, value)
                for cue, value in zip(case[4], read_targets, strict=True)]
    tape, grads, _ = branches[0]
    t = len(grads[0]) - 1
    derivative = grads[0][-1]
    head = int(np.argmax(np.linalg.norm(derivative, axis=-1)))
    groups = getattr(watched, "num_key_value_groups", 1)
    kv = head // groups
    affected = slice(kv * groups, (kv+1) * groups)
    q, _, v, scale = tape[t]
    dk = q[head] / (scale * np.dot(q[head], q[head]))
    dv = derivative[head] / np.linalg.norm(derivative[head])
    dv *= np.median(np.linalg.norm(v[kv, :len(case[1][0])], axis=-1))
    zero = np.zeros_like(dk)
    first = {"slot": None, "dose_index": None,
             "predictions": forecast(branches, affected, kv, 0, zero, zero)}
    candidates, caches = [first], [base]
    for at in use_slots:
        for i, (key, value) in enumerate(DOSES):
            edited, (kd, vd) = candidate(exp, base, watched.layer_idx, kv, at, dk*key, dv*value)
            predictions = forecast(branches, affected, kv, at, kd, vd)
            candidates.append({"slot": at, "dose_index": i, "predictions": predictions})
            caches.append(edited)
    shortlists = {p: shortlist(candidates, p) for p in POLICIES}
    chosen = {p: ranked[0] for p, ranked in shortlists.items()}
    # Policies are chosen before the native candidate outcomes are measured.
    checks = greedy_batch(exp, caches, [], case)
    for i, native in enumerate(checks):
        candidates[i]["native"] = native
    # Force independent serial replay of every selected proposal and exact opportunity.
    for i in {i for ranked in shortlists.values() for i in ranked} | {0}:
        native = candidates[i]["native"]
        if not native["serial"]:
            verified = readouts(exp, caches[i], case)
            native["batch_token_disagreed"] = any(native["reads"][x]["tokens"] != v["tokens"]
                                                  for x, v in verified.items())
            native.update(reads=verified, serial=True)
    return {"layer": watched.layer_idx, "kv_head": kv, "target": read_targets[0],
            "guard_targets": read_targets[1:], "candidates": candidates, "selected": chosen,
            "shortlists": shortlists}


def natural_case(exp, prompt):
    text, cue = prompt.rsplit(". ", 1)
    text += "."
    tokens = exp.ids(text)
    questions = [exp.ids(" " + cue), exp.ids("\nThe topic is"), exp.ids("\nIn the passage, the")]
    with torch.no_grad():
        base = exp.prefill(tokens)
        original = decode(exp, base, questions[0])
        alternate = decode(exp, base, questions[0], alternate=True)
        old, context = (decode(exp, base, question) for question in questions[1:])
    # Match native greedy tie-breaking, then exclude that token from the alternate.
    if original[0] == alternate[0]:
        raise ValueError("The untied runner-up should differ from the clean greedy token.")
    return base, ((text, text), (tokens, tokens), (old, alternate), context, questions, {})


def totals(rows):
    def scores(chosen):
        reads = chosen["native"]["reads"]
        return bool(reads["notebook"]["exact"]), bool(reads["archive"]["exact"] and reads["country"]["exact"])

    out = {"n": len(rows), "oracle_joint": 0, "native_joint_candidates": 0,
           **{p: {"joint": 0, "target": 0, "guards": 0, "no_edit": 0, "top_two_joint": 0} for p in POLICIES}}
    for row in rows:
        options = row["candidates"]
        positives = sum(all(scores(c)) for c in options)
        out["oracle_joint"] += positives > 0
        out["native_joint_candidates"] += positives
        for p, i in row["selected"].items():
            target, guards = scores(options[i])
            out[p]["target"] += target
            out[p]["guards"] += guards
            out[p]["joint"] += target and guards
            out[p]["no_edit"] += i == 0
            out[p]["top_two_joint"] += any(all(scores(options[j])) for j in row["shortlists"][p])
    return out


def run(paths, device, progress):
    torch.set_num_threads(2)
    report = {"source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "doses": DOSES,
              "families": {}, "natural_prompts": PROMPTS[:4]}
    index = CatalogueIndex()
    for family, path in paths.items():
        if family == "qwen":
            exp, module = Experiment(path, device), modeling_qwen3_5
            exp.model.set_attn_implementation("eager")
            layers = [exp.layers[i].self_attn for i in (7, 19)]
        else:
            exp, module = NativeGPT(path), modeling_gpt2
            layers = [exp.layers[i].attn for i in (len(exp.layers)//2 - 1, len(exp.layers)-1)]
        exp.model.requires_grad_(False)
        results, facts = [], []
        for j, text in enumerate(PROMPTS[:4]):
            base, case = natural_case(exp, text)
            for layer in layers:
                results.append({"prompt": j, **measure(exp, module, layer, base, case,
                                                        candidate_slots(len(case[1][0])))})
            progress(family, {"checkpoint": path.name, "results": results, "totals": totals(results)})
            print(family, "continuation", j, flush=True)
        if family == "qwen":
            for subject, original, target in NOTEBOOK_CASES:
                case = prepare(exp, subject, original, target, DISTRACTOR)
                if case is None:
                    facts.append({"subject": subject, "excluded": "token boundaries"})
                    continue
                with torch.no_grad():
                    base = exp.prefill(case[1][0])
                    old, alternate = case[2]
                    observed = [decode(exp, base, q, len(y)) for q, y in
                                zip(case[4], (old, old, case[3]), strict=True)]
                if observed != [old, old, case[3]] or old == alternate:
                    facts.append({"subject": subject, "excluded": "initial exact recall", "observed": observed})
                    continue
                slots = (case[-1]["first"].start, case[-1]["second"].start, len(case[1][0])-1)
                facts.append({"subject": subject, **measure(exp, module, layers[-1], base, case, slots)})
                print(family, "notebook", subject, flush=True)
        overall = totals(results)
        report["families"][family] = {"checkpoint": path.name, "results": results, "totals": overall}
        if facts:
            report["families"][family]["notebook"] = facts
            report["families"][family]["notebook_totals"] = totals([r for r in facts if "excluded" not in r])
        index = index.add(CatalogueEntry.create(f"attention.persistent_guarded_policy.{family}", "motif",
                          "Candidate selection with multi-token protected margins",
                          tags=("attention", "persistent_cache", "guarded_generation", family),
                          evidence={"checkpoint": path.name, "counts": overall,
                                    "scope": "two-token counterfactual continuation and two protected branches"}))
        del exp, layers, layer, base
        if family == "qwen" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {**report, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("qwen", "gpt2", "distilgpt2", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    paths = {name: getattr(args, name) for name in ("qwen", "gpt2", "distilgpt2")}
    partial = args.output.with_suffix(".partial.json")
    by_model = {}

    def checkpoint(family, results):
        by_model[family] = results
        partial.write_text(json.dumps(by_model, indent=2, allow_nan=False), encoding="utf8")

    result = run(paths, args.device, checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf8")
