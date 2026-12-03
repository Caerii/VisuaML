"""Time verified Qwen edits with early rejection and reusable prefix caches."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_guard_bank as guards
import bench_qwen_guard_refinement as refinement
import bench_qwen_one_pass_guards as one_pass
import qwen35_warm_chunk as warm_chunk
from visuaml.fast_weights import greedy_prefix, value_guard_geometry
from visuaml.fast_weights.greedy_prefix import verify_greedy_prefix
from visuaml.fast_weights.value_guard_geometry import FixedValueProjection, max_guarded_value_projection


PROMPTS = (
    "The seamstress laid the jacket on a cutting table and counted the buttons twice. A customer had brought "
    "a sketch of the missing clasp, so she set the sketch beside her box of pins and measured the empty space.",
    "A baker took two loaves from the oven at the same time and set them on different shelves. One had been "
    "made with a little more water, and he wanted to compare the crusts after both loaves had cooled.",
    "A narrow lane led from the school gate past the playing field. The caretaker followed it after breakfast, "
    "checking each lamp along the fence before reaching the corner where the path turned toward the road.",
    "To keep a row of young plants upright, put thin sticks into the soil a few inches from each stem. "
    "Tie the plants loosely and leave space for their stems to grow when the weather gets warmer.",
    "The museum's register listed a small wooden box that had been moved during a repainting. An assistant "
    "opened the spare cabinet and found a handwritten card tucked under the tray where the box used to sit.",
    "A ferry passenger folded the paper schedule and placed it in a coat pocket. At the next landing she "
    "checked the sign above the dock, counted the stops remaining, and looked for a seat by the window.",
)
POLICIES = (
    ("always_weighted_cold2", "cold", 2, ("weighted",)),
    ("local_first_cold2", "cold", 2, ("local", "weighted")),
    ("local_first_warm2", "warm", 2, ("local", "weighted")),
    ("local_first_warm4", "warm", 4, ("local", "weighted")),
)
PREFIX, HEAD, STEPS = guards.PREFIX, guards.HEAD, guards.STEPS
DOSE, COSINE = guards.DOSE, .94


class CascadeReplay(guards.BankReplay):
    @property
    def linear_layers(self):
        return tuple((i, layer.linear_attn) for i, layer in enumerate(self.model.model.language_model.layers)
                     if hasattr(layer, "linear_attn"))

    @torch.no_grad()
    def stock_prefill(self, ids):
        with patch.object(self.layer, "chunk_gated_delta_rule", self.original):
            return self.model(input_ids=ids, use_cache=True, logits_to_keep=1)

    @torch.no_grad()
    def cold_prefill(self, ids, edit=None, capture=False):
        self.edits, self.gradient, self.capture = edit, False, capture
        try:
            result = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            return result, self.reads[0].double().numpy()
        finally:
            self.capture = False

    @torch.no_grad()
    def warm_prefill(self, ids, saved, edit=None, capture=False):
        cache = deepcopy(saved)
        if edit is not None:
            memory = cache.layers[refinement.LAYER].recurrent_states[0, HEAD]
            before = memory.double()
            memory.add_(torch.from_numpy(edit[0]).float())
            self.doses = np.array([float((memory.double() - before).norm())])
        with warm_chunk.retained_linear_states(self.linear_layers, cache, block=False):
            kernel = self.layer.chunk_gated_delta_rule

            def disclose(q, k, v, **kwargs):
                if capture:
                    args = (q, k, v, kwargs["g"], kwargs["beta"])
                    self.operands = tuple(t[0, :, HEAD].detach().contiguous() for t in args)
                out, state = kernel(q, k, v, **kwargs)
                self.reads = out[:, :, HEAD].detach()
                return out, state

            with patch.object(self.layer, "chunk_gated_delta_rule", disclose):
                result = self.model(input_ids=ids[:, PREFIX:], past_key_values=cache, use_cache=True, logits_to_keep=1)
        return result, self.reads[0].double().numpy()

    @torch.no_grad()
    def advance(self, cursor, token):
        with patch.object(self.layer, "chunk_gated_delta_rule", self.original):
            return self.model(input_ids=torch.tensor([[token]]), past_key_values=cursor.past_key_values,
                              use_cache=True, logits_to_keep=1)


def winner(cursor):
    return int(cursor.logits[0, -1].argmax())


def native_prefix(replay, cursor, count):
    tokens = []
    for i in range(count):
        tokens.append(winner(cursor))
        if i + 1 < count:
            cursor = replay.advance(cursor, tokens[-1])
    return tuple(tokens), cursor


def finish(replay, cursor, tokens, eos):
    tokens = list(tokens)
    while len(tokens) < STEPS and tokens[-1] != eos:
        cursor = replay.advance(cursor, tokens[-1])
        tokens.append(winner(cursor))
    return tokens


def weighted_guard(replay, ids, clean_first, key):
    sequence = torch.cat((ids, torch.tensor([[clean_first]])), dim=1)
    logits = replay.logits(sequence, gradient=True)[0, -2:]
    rivals = torch.topk(logits.detach(), 3, dim=-1).indices
    scores = refinement.margins(logits, rivals).flatten()
    weights = 1 / np.maximum(scores.detach().double().numpy(), one_pass.WEIGHT_FLOOR)
    weights /= weights.sum()
    objective = scores @ torch.as_tensor(weights, dtype=scores.dtype)
    gradient = torch.autograd.grad(objective, replay.leaf)[0].detach().double().numpy()
    program = guards.read_program(replay.operands)
    return program.pullback_edit_value(gradient, key)[None]


def run_policy(replay, ids, stock, eos, reference, preference, route, horizon, policies):
    started = perf_counter()
    saved = replay.stock_prefill(ids[:, :PREFIX]).past_key_values if route == "warm" else None

    def prefill(edit=None, capture=False):
        return replay.warm_prefill(ids, saved, edit, capture) if route == "warm" else replay.cold_prefill(ids, edit, capture)

    clean, base_reads = prefill(capture=True)
    program = guards.read_program(replay.operands)
    key = guards.address(program)
    gain = float((program.influence[-1] @ key) * COSINE)
    clean_tokens, clean_cursor = native_prefix(replay, clean, horizon)
    prep = perf_counter() - started
    if list(clean_tokens) != stock[:horizon] or eos in clean_tokens:
        raise AssertionError("The clean verification prefix disagreed with the stock model or ended early.")
    surface = FixedValueProjection(reference, COSINE)
    paid = 0
    adjoint_seconds = 0.
    trials = []
    accepted = None
    accepted_tokens, accepted_cursor = clean_tokens, clean_cursor
    if gain >= guards.TARGET_MIN:
        for name in policies:
            if name == "weighted":
                start = perf_counter()
                rows = weighted_guard(replay, ids, clean_tokens[0], key)
                adjoint_seconds += perf_counter() - start
                paid += 1
                if COSINE > max_guarded_value_projection(reference, rows):
                    trials.append({"method": name, "status": "infeasible"})
                    continue
            else:
                rows = np.empty((0, len(reference)))
            value = surface.guarded_direction(rows, preference)
            start = perf_counter()
            cursor, reads = prefill(np.outer(key, value)[None])
            actual = reads - base_reads
            expected = program.edit_shift(key[:, None], value[None, :])
            read_error = float(np.max(np.abs(actual - expected)))
            target = float(actual[-1] @ reference)
            dose = float(replay.doses[0])
            if read_error > 5e-6 or abs(target - gain) > 5e-6 or abs(dose - DOSE) > 1e-5:
                raise AssertionError("Candidate replay violated the fixed read target or stored dose.")
            checked = verify_greedy_prefix(cursor, clean_tokens, winner=winner, advance=replay.advance)
            trials.append({"method": name, "status": "accepted" if checked.accepted else "rejected",
                           "native_seconds": perf_counter() - start, "matched_tokens": len(checked.tokens),
                           "first_mismatch": checked.first_mismatch, "target": target, "dose": dose,
                           "max_read_error": read_error})
            if checked.accepted:
                accepted = name
                accepted_tokens, accepted_cursor = checked.tokens, checked.cursor
                break
    decision_seconds = perf_counter() - started
    continuation_start = perf_counter()
    tokens = finish(replay, accepted_cursor, accepted_tokens, eos)
    continuation_seconds = perf_counter() - continuation_start
    return {"route": route, "gate": horizon, "target": gain, "accepted": accepted, "trials": trials,
            "backward_passes": paid, "prep_seconds": prep, "adjoint_seconds": adjoint_seconds,
            "decision_seconds": decision_seconds, "continuation_seconds": continuation_seconds,
            "end_to_end_seconds": decision_seconds + continuation_seconds, "tokens": tokens,
            "full_match": tokens == stock, "shared_prefix": guards.shared_prefix(stock, tokens)}


def run(checkpoint, bank_path):
    torch.set_num_threads(2)
    bank_text = bank_path.read_text(encoding="utf-8")
    bank = json.loads(bank_text)
    if (bank["format"] != "visuaml-qwen-guard-bank-v1" or bank["revision"] != checkpoint.name
            or bank["layer"] != refinement.LAYER or bank["head"] != HEAD or bank["prefix"] != PREFIX):
        raise ValueError("The saved reference vector must match the checkpoint and intervention site.")
    reference = np.asarray(bank["reference_value"])
    preference = np.asarray(bank["value_preference"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
    replay = CascadeReplay(model)
    rows, screen = [], []
    try:
        for i, prompt in enumerate(PROMPTS):
            ids = guards.prompt_ids(tokenizer, prompt)
            first = replay.stock_prefill(ids)
            scores = torch.topk(first.logits[0, -1], 2).values
            second = replay.advance(first, winner(first))
            next_scores = torch.topk(second.logits[0, -1], 2).values
            screen.append({"prompt": i, "ids": ids[0].tolist(),
                           "clean_margins": [float(scores[0] - scores[1]), float(next_scores[0] - next_scores[1])]})
        sorted_rows = sorted(screen, key=lambda r: min(r["clean_margins"]))
        cohort = [(row, "tight") for row in sorted_rows[:2]] + [(row, "wide") for row in sorted_rows[-2:]]
        for case, stratum in cohort:
            ids = torch.tensor([case["ids"]])
            stock_cursor = replay.stock_prefill(ids)
            stock = finish(replay, stock_cursor, (winner(stock_cursor),), tokenizer.eos_token_id)
            if len(stock) != STEPS:
                raise ValueError("Selected prompt ended before the requested greedy horizon.")
            arms = {}
            # Rotate order independently of native outcomes to reduce order effects.
            offset = len(rows) % len(POLICIES)
            for name, route, gate, methods in (*POLICIES[offset:], *POLICIES[:offset]):
                arms[name] = run_policy(replay, ids, stock, tokenizer.eos_token_id, reference, preference, route, gate, methods)
            rows.append({**case, "stratum": stratum, "stock_tokens": stock, "arms": arms})
            print(checkpoint.name, case["prompt"], {k: v["accepted"] for k, v in arms.items()}, flush=True)
    finally:
        replay.close()
    return {"format": "visuaml-qwen-guard-cascade-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "prompts": PROMPTS, "screen": screen, "dose": DOSE, "cosine": COSINE, "steps": STEPS,
            "rows": rows, "bank_lf_sha256": sha256(bank_text.encode("utf-8")).hexdigest(),
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                       (__file__, guards.__file__, one_pass.__file__, refinement.__file__, greedy_prefix.__file__,
                        value_guard_geometry.__file__, warm_chunk.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint, args.bank)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
