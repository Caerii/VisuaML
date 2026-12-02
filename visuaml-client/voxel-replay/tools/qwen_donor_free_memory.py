"""Construct and verify target-conditioned edits to Qwen's recurrent cache."""
import argparse
from copy import copy, deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from fast_weight_math import effective_queries
from fast_weight_output_solver import address_basis, bounded_step
from qwen_fast_weight_lab import FROZEN_HEADS, operands, trace
from qwen_memory_cases import FACT_SUFFIX, RECALL_SUFFIX, prefix
from trace_qwen_memory_edit import Experiment


GOAL = 0.5
RADIUS = 0.20
BUDGET = 0.60
GUARD_TOLERANCE = 1.0
ITERATIONS = 4
TARGET_CASES = (
    ("France", "Poland", " Paris", " Warsaw"),
    ("Japan", "Finland", " Tokyo", " Helsinki"),
    ("Spain", "Norway", " Madrid", " Oslo"),
    ("Sweden", "Portugal", " Stockholm", " Lisbon"),
    ("Italy", "China", " Rome", " Beijing"),
    ("Germany", "Greece", " Berlin", " Athens"),
    ("Austria", "Egypt", " Vienna", " Cairo"),
    ("Mexico", "Canada", " Mexico", " Ottawa"),
    ("Greece", "France", " Athens", " Paris"),
    ("Ireland", "Belgium", " Dublin", " Brussels"),
)
DUAL_CASES = (
    ("France", " Paris", " Rome", "coal", " black", " green"),
    ("Japan", " Tokyo", " Berlin", "snow", " white", " blue"),
    ("Spain", " Madrid", " Vienna", "grass", " green", " red"),
    ("Italy", " Rome", " Oslo", "milk", " white", " black"),
)


@dataclass(frozen=True)
class Request:
    id: str
    prompt: str
    oracle_prompt: str
    outputs: tuple
    code: str


def fixtures():
    for i, (country, other, old, new) in enumerate(TARGET_CASES):
        code = ("red moon", "blue star", "green door", "black bird")[i % 4]
        yield Request(f"country-{i + 1}", prefix(country, code), prefix(other, code),
                      ((FACT_SUFFIX, old, new),), code)
    for i, (country, old, new, item, old_color, new_color) in enumerate(DUAL_CASES):
        code = ("red moon", "blue star", "green door", "black bird")[i]
        capital = f"The capital of {country} is"
        color = f"The usual color of {item} is"

        def record(city, pigment):
            return f"Notebook code: {code}.\n{capital}{city}.\n{color}{pigment}."

        yield Request(f"dual-{i + 1}", record(old, old_color), record(new, new_color),
                      ((f"\n{capital}", old, new), (f"\n{color}", old_color, new_color)), code)


def clone_graph(cache):
    # The native recurrence writes to its cache in place. A new set of
    # buffers at every step leaves earlier autograd versions intact.
    new = copy(cache)
    new.layers = [copy(layer) for layer in cache.layers]
    for layer in new.layers:
        for field in ("conv_states", "recurrent_states", "keys", "values"):
            value = getattr(layer, field, None)
            if value is not None:
                setattr(layer, field, value.clone())
    return new


def margin(logits, desired, rival=None, soft=False):
    logits = logits[0, -1].float()
    if rival is None:
        indices = torch.topk(logits, 2).indices.tolist()
        rival = indices[1] if indices[0] == desired else indices[0]
    score = logits[desired] - logits[rival]
    if soft:
        # Smooth the backward direction across competing answers while the
        # exact full-vocabulary margin still governs acceptance.
        candidates = logits.masked_fill(torch.arange(logits.numel(), device=logits.device) == desired, -torch.inf)
        smooth = logits[desired] - candidates.logsumexp(dim=0)
        score = score.detach() + (smooth - smooth.detach())
    return score, rival


class Problem:
    def __init__(self, exp, fixture, rank=None):
        self.exp, self.fixture = exp, fixture
        self.prefix = exp.ids(fixture.prompt)
        self.targets = []
        for question, recipient, desired in fixture.outputs:
            suffix = exp.ids(question)
            old, new = exp.ids(recipient), exp.ids(desired)
            if exp.ids(fixture.prompt + question) != self.prefix + suffix or len(old) != 1 or len(new) != 1:
                raise ValueError("target_tokenization")
            self.targets.append((suffix, old[0], new[0]))
        self.recall = exp.ids(RECALL_SUFFIX)
        self.code = exp.ids(" " + fixture.code)
        self.retention_prompts = {
            "paraphrase": exp.ids("\nThe notebook code is"),
            "intervening_sentence": exp.ids("\nKeep this record for later." + RECALL_SUFFIX),
            "unrelated_records": exp.ids("\nOther pages list the day's weather. A green pen rests on the desk." + RECALL_SUFFIX),
        }
        if len(self.code) != 2 or exp.ids(fixture.prompt + RECALL_SUFFIX) != self.prefix + self.recall:
            raise ValueError("recall_tokenization")
        self.guard_tokens = [(self.recall + self.code[:i], token) for i, token in enumerate(self.code)]
        self.rank = rank or len(self.targets)
        self.shape = (len(FROZEN_HEADS), self.rank, exp.head_width)
        self.layers = {}
        for index, (layer, head) in enumerate(FROZEN_HEADS):
            self.layers.setdefault(layer, []).append((index, head))
        with torch.no_grad():
            self.base = exp.prefill(self.prefix)

    def zeros(self):
        return np.zeros(np.prod(self.shape), dtype=np.float32)

    def candidate(self, matrix_updates):
        cache = clone_graph(self.base)
        for layer, edits in self.layers.items():
            indices, heads = zip(*edits)
            native = cache.layers[layer].recurrent_states
            delta = torch.zeros_like(native[0]).index_add(
                0, torch.as_tensor(heads, device=native.device), matrix_updates[list(indices)].to(native.dtype),
            )
            cache.layers[layer].recurrent_states = native + delta.unsqueeze(0)
        return cache

    def matrices(self, basis, a):
        return basis @ a.reshape(self.shape)

    def step(self, suffix, cache):
        for i, token in enumerate(suffix):
            output = self.exp.step([[token]], cache)
            if i + 1 < len(suffix):
                cache = clone_graph(output.past_key_values) if torch.is_grad_enabled() else output.past_key_values
        return output

    def addresses(self):
        with torch.no_grad():
            histories = [trace(self.exp, self.base, suffix, FROZEN_HEADS) for suffix, _, _ in self.targets]
            guard = trace(self.exp, self.base, self.recall + self.code[:-1], FROZEN_HEADS)
        targets, guards = [], []
        for head in FROZEN_HEADS:
            def pulled(rows):
                keys, _, decay, beta, q = operands(rows)
                return effective_queries(keys, decay, beta, q)
            targets.append(np.stack([pulled(t[head])[-1] for t in histories]))
            guards.append(pulled(guard[head]))
        return targets, guards

    def basis(self, vectors, guards, protect):
        b, receipts = zip(*(address_basis(t, g if protect else g[:0], self.rank)
                            for t, g in zip(vectors, guards)))
        return torch.as_tensor(np.asarray(b), dtype=torch.float32, device=self.exp.device), receipts

    def evaluate(self, cache, target_prompts=None):
        with torch.no_grad():
            answers = []
            for i, (suffix, original, desired) in enumerate(self.targets):
                s = suffix if target_prompts is None else target_prompts[i]
                out = self.exp.replay(s, deepcopy(cache))
                actual = int(out.logits[0, -1].argmax().item())
                score, rival = margin(out.logits, desired)
                # Use one decode per prompt and continue the same state.
                continuation = [actual]
                for _ in range(2):
                    out = self.exp.step([[continuation[-1]]], out.past_key_values)
                    continuation.append(int(out.logits[0, -1].argmax().item()))
                generated = self.exp.tokenizer.decode(continuation)
                target_text = self.exp.tokenizer.decode([desired])
                tail = generated[len(target_text):].lstrip(" ")
                complete = generated.startswith(target_text) and (not tail or tail[0] in ".!?\u2026\u3002\u3001\r\n")
                answers.append({
                    "token": actual, "text": self.exp.tokenizer.decode([actual]), "target": desired,
                    "original": original, "exact": actual == desired, "margin": float(score.item()),
                    "top_rival": rival, "continued_text": generated, "bounded_answer": complete,
                })
            code = self.exp.generate_exact(self.recall, deepcopy(cache), self.code)
            held = {name: self.exp.generate_exact(prompt, deepcopy(cache), self.code)
                    for name, prompt in self.retention_prompts.items()}
        return {"answers": answers, "code": code, "held_code": held["paraphrase"], "retention_probes": held}

    def measure(self, basis, coeff, rivals=None, gradient=False, smooth=False):
        a = torch.as_tensor(coeff, device=self.exp.device, dtype=torch.float32).requires_grad_(gradient)
        vals, jac, selected_rivals = [], [], []
        definitions = [(q, target, None) for q, _, target in self.targets]
        definitions += [(q, token, None if rivals is None else rivals[i])
                        for i, (q, token) in enumerate(self.guard_tokens)]
        with torch.set_grad_enabled(gradient):
            for i, (suffix, desired, rival) in enumerate(definitions):
                logits = self.step(suffix, self.candidate(self.matrices(basis, a))).logits
                score, chosen = margin(logits, desired, rival, soft=smooth and gradient and i < len(self.targets))
                selected_rivals.append(chosen)
                vals.append(float(score.detach().item()))
                if gradient:
                    jac.append(torch.autograd.grad(score, a)[0].detach().cpu().numpy())
        return np.asarray(vals), np.asarray(jac), selected_rivals[len(self.targets):]

    def oracle(self, basis, addresses):
        before = self.exp.ids(self.fixture.oracle_prompt)
        if len(before) != len(self.prefix):
            return {"excluded": "oracle_length"}
        if any(self.exp.ids(self.fixture.oracle_prompt + q) != before + t[0]
               for (q, _, _), t in zip(self.fixture.outputs, self.targets)):
            return {"excluded": "oracle_boundary"}
        with torch.no_grad():
            donor = self.exp.prefill(before)
            difference = torch.stack([
                self.exp.state(donor, i)[0, h] - self.exp.state(self.base, i)[0, h]
                for i, h in FROZEN_HEADS
            ]).float()
            whole = self.evaluate(self.candidate(difference))
            # Match the donor's read change in the same projected address
            # basis, with an independent least-squares oracle solve.
            columns = basis.cpu().numpy().astype(np.float64)
            values = difference.cpu().numpy().astype(np.float64)
            coefficients, residuals = [], []
            for address, b, delta in zip(addresses, columns, values):
                wanted = address @ delta
                design = address @ b
                coeff = np.linalg.lstsq(design, wanted, rcond=1e-7)[0]
                coefficients.append(coeff)
                residuals.append(float(np.linalg.norm(design @ coeff - wanted)))
            reduced = basis @ torch.as_tensor(np.asarray(coefficients), dtype=basis.dtype, device=basis.device)
            low_rank = self.evaluate(self.candidate(reduced))
        return {"whole_selected": whole, "donor_conditioned_rank_one_or_two": low_rank, "oracle_residuals": residuals}


def solve(problem, basis, iterative):
    n = len(problem.targets)
    coeff = problem.zeros()
    values, jac, rivals = problem.measure(basis, coeff, gradient=True, smooth=iterative)
    reference = values[n:].copy()
    history = []

    def merit(scores):
        guard = np.maximum(np.abs(scores[n:] - reference) - GUARD_TOLERANCE, 0)
        return float(np.maximum(GOAL - scores[:n], 0).sum() + 2 * guard.sum())

    for i in range(ITERATIONS if iterative else 1):
        guard = jac[n:] if iterative and i else jac[:0]
        drift = values[n:] - reference if guard.size else values[:0]
        step, predicted_residual = bounded_step(jac[:n], values[:n], guard, drift, GOAL, RADIUS)
        best = None
        for fraction in (1.0, 0.5, 0.25) if iterative else (1.0,):
            trial = (coeff + fraction * step).astype(np.float32)
            norm = np.linalg.norm(trial)
            if norm > BUDGET:
                trial *= BUDGET / norm
            measured, _, _ = problem.measure(basis, trial, rivals)
            if best is None or merit(measured) < merit(best[1]):
                best = (trial, measured, fraction)
        trial, measured, fraction = best
        history.append({
            "iteration": i, "accepted": merit(measured) < merit(values), "fraction": fraction,
            "margin": measured[:n].tolist(), "protected_margin_change": (measured[n:] - reference).tolist(),
            "coefficient_norm": float(np.linalg.norm(trial)), "unclipped_linear_residual": predicted_residual,
        })
        if merit(measured) >= merit(values):
            break
        coeff, values = trial, measured
        if merit(values) == 0 or not iterative or i + 1 == ITERATIONS:
            break
        values, jac, _ = problem.measure(basis, coeff, rivals, gradient=True, smooth=iterative)
    return coeff, history


def residual_control(p, baseline):
    head = p.exp.model.lm_head
    rows = torch.stack([
        head.weight[a["target"]].float() - head.weight[a["top_rival"]].float()
        for a in baseline["answers"]
    ]).detach().cpu().numpy()
    gaps = np.asarray([a["margin"] for a in baseline["answers"]])
    step, error = bounded_step(rows, gaps, rows[:0], gaps[:0], GOAL, BUDGET)
    shift = torch.as_tensor(step, device=p.exp.device)

    def add(module, args):
        return (args[0] + shift.to(args[0].dtype), *args[1:])

    handle = head.register_forward_pre_hook(add)
    try:
        result = p.evaluate(p.base)
    finally:
        handle.remove()
    return {**result, "residual_norm": float(np.linalg.norm(step)), "linear_residual": error}


def trajectory_audit(exp, problem, edited, captured):
    # Replaying clean queries and gates only predicts the contribution of
    # the initial edit. A second native replay reveals downstream changes.
    sides = (("target", problem.targets[0][0]), ("protected", problem.recall + problem.code[:-1]))
    metrics = []
    save_representative = not captured
    for kind, suffix in sides:
        clean = trace(exp, problem.base, suffix, FROZEN_HEADS)
        changed = trace(exp, edited, suffix, FROZEN_HEADS)
        for head in FROZEN_HEADS:
            left, right = clean[head], changed[head]
            keys, _, retention, strength, queries = operands(left)
            initial_change = right[0]["pre"] - left[0]["pre"]
            predicted = effective_queries(keys, retention, strength, queries) @ initial_change
            actual = np.asarray([b["read"] - a["read"] for a, b in zip(left, right)])
            frozen, live = np.linalg.norm(predicted, axis=1), np.linalg.norm(actual, axis=1)
            metrics.append({
                "probe": kind, "head": head, "frozen_max_read_change": float(frozen.max()),
                "live_max_read_change": float(live.max()),
                "forecast_error": float(np.linalg.norm(actual - predicted, axis=1).max()),
                "operand_drift": {
                    field: float(max(np.linalg.norm(np.asarray(b[field]) - a[field]) for a, b in zip(left, right)))
                    for field in ("query", "key", "value", "retention", "strength", "post")
                },
            })
            if kind == "protected" and head in FROZEN_HEADS[:2] and save_representative:
                for label, rows in (("clean", left), ("edited", right)):
                    for field in rows[0]:
                        captured[f"{problem.fixture.id}_{label}_{head[0]}_{head[1]}_{field}"] = np.asarray(
                            [r[field] for r in rows], dtype=np.float32
                        )
    return metrics


def evaluate_case(exp, request, random, captured, include_oracles):
    try:
        p = Problem(exp, request)
    except ValueError as exc:
        return {"id": request.id, "excluded": str(exc)}
    baseline = p.evaluate(p.base)
    if not baseline["code"]["exact"] or any(a["token"] != a["original"] for a in baseline["answers"]):
        return {"id": request.id, "excluded": "clean_behavior", "clean": baseline}
    target_vectors, guard_vectors = p.addresses()
    protected, info = p.basis(target_vectors, guard_vectors, True)
    ordinary, _ = p.basis(target_vectors, guard_vectors, False)
    arms = {"clean": baseline}
    for name, basis, iterate in (("gradient", ordinary, False), ("protected_once", protected, False),
                                 ("protected_live", protected, True)):
        clock = perf_counter()
        coeff, history = solve(p, basis, iterate)
        with torch.no_grad():
            matrix = p.matrices(basis, torch.as_tensor(coeff, device=exp.device))
            cache = p.candidate(matrix)
            arms[name] = p.evaluate(cache)
        arms[name].update(norm=float(np.linalg.norm(coeff)), history=history, wall_seconds=perf_counter()-clock)
        if name == "protected_live":
            sample = random.normal(size=coeff.shape).astype(np.float32)
            sample *= np.linalg.norm(coeff) / np.linalg.norm(sample)
            with torch.no_grad():
                arms["random"] = p.evaluate(p.candidate(p.matrices(protected, torch.as_tensor(sample, device=exp.device))))
                arms["random"]["norm"] = float(np.linalg.norm(sample))
                arms[name]["trajectory"] = trajectory_audit(exp, p, cache, captured)
    prompts = [exp.ids(f"\nUse {new.strip()} as the following answer.") + t[0]
               for (_, _, new), t in zip(request.outputs, p.targets)]
    arms["prompt"] = p.evaluate(p.base, prompts)
    arms["residual"] = residual_control(p, baseline)
    oracle = p.oracle(protected, target_vectors) if include_oracles else {"excluded": "disabled"}
    return {"id": request.id, "arms": arms, "basis": info, "oracle": oracle}


def run(args):
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    random = np.random.default_rng(46311)
    captured = {}
    cases = [item for item in fixtures() if not args.case or item.id in args.case]
    receipt = {
        "checkpoint": args.checkpoint.name, "environment": [torch.__version__, transformers.__version__, args.device],
        "goal": GOAL, "state_budget": BUDGET, "guard_tolerance": GUARD_TOLERANCE,
        "iterations": ITERATIONS, "time_step_radius": RADIUS, "selected_heads": FROZEN_HEADS,
        "acceptance": {"cohort": "first eight eligible singles in fixture order", "fact_successes": 6,
                       "fact_margin": GOAL, "required_exact_codes": 8},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixtures": [vars(case) for case in cases], "rows": [],
    }
    for case in cases:
        result = evaluate_case(exp, case, random, captured, not args.skip_oracles)
        receipt["rows"].append(result)
        print(case.id, result.get("excluded", "measured"), flush=True)
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
    if captured:
        np.savez_compressed(args.output.with_suffix(".npz"), **captured)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--case", action="append")
    p.add_argument("--skip-oracles", action="store_true")
    run(p.parse_args())
