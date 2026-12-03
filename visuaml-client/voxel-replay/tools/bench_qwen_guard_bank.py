"""Fit reusable value guards and test native greedy decoding on new prompts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_delta_downstream_guards as base
import bench_qwen_delta_read_program as read_bench
import bench_qwen_guard_refinement as refinement
from visuaml.fast_weights import constraints, delta_read_program, value_guard_geometry
from visuaml.fast_weights.delta_read_program import compile_delta_reads
from visuaml.fast_weights.value_guard_geometry import FixedValueProjection, max_guarded_value_projection


FIT = refinement.PROMPTS
TEST = (
    "The glassblower set the warm bowl on a padded bench while the apprentices waited beside the furnace. "
    "She chose a long pair of tongs from the rack and explained how the lip should bend when the glass cooled.",
    "A baker testing a new loaf sliced the first batch while it was still warm. The center seemed damp, "
    "so he wrote the baking time on a label and turned the remaining loaf over to check the bottom crust.",
    "The meteorology club planned to compare readings from two thermometers. Each instrument was placed "
    "in a shaded box near the playing field so the afternoon measurements would avoid direct sunlight.",
    "A restorer was cataloging an old camera when she noticed two extra screws in the case. She set them "
    "beside the leather strap and looked up a drawing of the camera before deciding where they belonged.",
)
PREFIX, WINDOW = refinement.PREFIX, refinement.WINDOW
DOSE, HEAD, PROTECTED = refinement.DOSE, refinement.HEAD, refinement.PROTECTED
RANK, STEPS, FIT_POSITIONS = 4, 6, 2
TARGET_MIN = refinement.MIN_TARGET


class BankReplay(refinement.Replay):
    def __init__(self, model):
        self.capture = False
        super().__init__(model)

    def split(self, q, k, v, **kwargs):
        if self.capture:
            args = (q, k, v, kwargs["g"], kwargs["beta"])
            self.operands = tuple(t[0, PREFIX:, HEAD].detach().contiguous() for t in args)
        return super().split(q, k, v, **kwargs)

    @torch.no_grad()
    def prefill_read(self, ids):
        self.capture = True
        try:
            logits = self.logits(ids)[0, -1]
            return logits, read_program(self.operands)
        finally:
            self.capture = False

    @torch.no_grad()
    def greedy(self, ids, *, edits=None, native=False):
        self.edits, self.gradient = edits, False
        if native:
            self.layer.chunk_gated_delta_rule = self.original
        try:
            result = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            reads = None if native else self.reads.double().numpy()
            doses = None if edits is None else self.doses.copy()
            self.layer.chunk_gated_delta_rule = self.original
            logits, tokens = [], []
            for step in range(STEPS):
                row = result.logits[:, -1].double()
                token = row.argmax(dim=-1, keepdim=True)
                logits.append(row)
                tokens.append(token[:, 0])
                if step + 1 < STEPS:
                    result = self.model(input_ids=token, past_key_values=result.past_key_values,
                                        use_cache=True, logits_to_keep=1)
            return torch.stack(tokens, dim=1), torch.stack(logits, dim=1), reads, doses
        finally:
            self.layer.chunk_gated_delta_rule = self.split

    @torch.no_grad()
    def forced(self, ids, edits):
        self.edits, self.gradient = edits, False
        return self.model(input_ids=ids, use_cache=False, logits_to_keep=STEPS).logits.double()


def read_program(raw):
    key, value, query, decay, strength = read_bench.numpy_operands(raw)
    return compile_delta_reads(key, value, query, np.arange(1, len(key) + 1), decay, strength)


def address(program):
    target, protected = program.influence[-1], program.influence[list(PROTECTED)]
    direction, _ = base.target_direction(target, protected)
    return direction * DOSE


def guard_rows(replay, ids, clean_first, key):
    sequence = torch.cat((ids, clean_first.argmax().reshape(1, 1)), dim=1)
    logits = replay.logits(sequence, gradient=True)[0, -FIT_POSITIONS:]
    rivals = torch.topk(logits.detach(), 3, dim=-1).indices
    scores = refinement.margins(logits, rivals).flatten()
    gradients = [torch.autograd.grad(score, replay.leaf, retain_graph=i + 1 < len(scores))[0].detach().double().numpy()
                 for i, score in enumerate(scores)]
    program = read_program(replay.operands)
    return program.pullback_edit_value(np.stack(gradients), key)


def basis_fit(rows, rank):
    norms = np.linalg.norm(rows, axis=1)
    useful = norms > 1e-10
    normals = rows[useful] / norms[useful, None]
    basis, report = constraints.address_basis(normals, np.empty((0, rows.shape[1])), rank)
    return basis.T[:report["edit_rank"]], report["singular_values"]


def tv(logits, reference):
    return (logits.softmax(dim=-1) - reference.softmax(dim=-1)).abs().sum(dim=-1) / 2


def shared_prefix(reference, candidate):
    return next((i for i, (clean, test) in enumerate(zip(reference, candidate, strict=True)) if clean != test), len(reference))


def greedy_receipt(reference, candidate, clean_logits, changed_logits, eos):
    prefix = shared_prefix(reference, candidate)
    common_history = min(prefix + 1, len(reference))
    # History is shared through the decision which first differs. EOS ends
    # the meaningful trajectory when both streams selected it together.
    if eos in reference[:prefix]:
        prefix = reference.index(eos) + 1
        common_history = prefix
        exact = True
    else:
        exact = prefix == len(reference)
    def through_eos(tokens):
        return tokens[:tokens.index(eos) + 1] if eos in tokens else tokens
    return {"tokens": through_eos(candidate), "first_divergence": None if exact else prefix,
            "shared_prefix": prefix, "shared_history_tv": tv(changed_logits[:common_history],
                                                             clean_logits[:common_history]).tolist()}


def evaluate(replay, ids, bank, random_basis, value, preference, eos):
    start = perf_counter()
    clean, program = replay.prefill_read(ids)
    key = address(program)
    local_gain = float(program.influence[-1] @ key)
    target = .99 * min(.95, max_guarded_value_projection(value, bank),
                       max_guarded_value_projection(value, random_basis))
    feasibility_seconds = perf_counter() - start
    result = {"target_cosine": target, "target_scale": local_gain * target,
              "local_plan_seconds": feasibility_seconds}
    if result["target_scale"] < TARGET_MIN:
        return {"status": "insufficient_target_gain", **result}
    surface = FixedValueProjection(value, target)
    empty = np.empty((0, len(value)))
    start = perf_counter()
    directions = {"local_only": surface.guarded_direction(empty, preference),
                  "random_basis": surface.guarded_direction(random_basis, preference),
                  "frozen_bank": surface.guarded_direction(bank, preference)}
    result["bank_projection_seconds"] = perf_counter() - start

    # The comparator's fresh derivatives never influence bank selection,
    # budget admission, or direction construction.
    start = perf_counter()
    current_rows = guard_rows(replay, ids, clean, key)
    result["fresh_adjoint_seconds"] = perf_counter() - start
    feasible = max_guarded_value_projection(value, current_rows)
    result["fresh_feasible"] = bool(target <= feasible)
    if target <= feasible:
        directions["per_prompt"] = surface.guarded_direction(current_rows, preference)

    def explained(rows, basis):
        return float(np.linalg.norm(rows @ basis.T)**2 / max(np.linalg.norm(rows)**2, 1e-30))

    result["held_gradient_energy_bank"] = explained(current_rows, bank)
    result["held_gradient_energy_random"] = explained(current_rows, random_basis)
    nearest = torch.topk(clean, 2).values
    result["first_margin"] = float(nearest[0] - nearest[1])
    names = ["sham", *directions]
    matrix = np.vstack((np.zeros_like(value), *directions.values()))
    if (not np.allclose(matrix[1:] @ value, target, atol=1e-12, rtol=0)
            or not np.allclose(np.linalg.norm(matrix[1:], axis=1), 1., atol=1e-12, rtol=0)):
        raise AssertionError("Compared guards do not share an edit norm and target scalar.")
    edits = key[None, :, None] * matrix[:, None, :]
    stock, stock_logits, _, _ = replay.greedy(ids, native=True)
    generated, free_logits, reads, doses = replay.greedy(ids.expand(len(names), -1), edits=edits)
    clean_tokens = generated[0].tolist()
    control = greedy_receipt(stock[0].tolist(), clean_tokens, stock_logits[0], free_logits[0], eos)
    result["stock_replay_control"] = control
    if eos in clean_tokens[:-1]:
        return {"status": "short_clean_generation", **result}
    fixed_ids = torch.cat((ids, generated[0:1, :-1]), dim=1)
    forced_logits = replay.forced(fixed_ids.expand(len(names), -1), edits)
    arms = {}
    for i, name in enumerate(names[1:], start=1):
        measured = reads[i] - reads[0]
        proposed = program.edit_shift(key[:, None], matrix[i, None, :])
        gap = float(np.max(np.abs(measured - proposed)))
        gain = float(measured[-1] @ value)
        if gap > read_bench.TOL or abs(gain - result["target_scale"]) > 5e-6 or abs(doses[i] - DOSE) > 1e-5:
            raise AssertionError("Native generation failed its matched read or edit audit.")
        arms[name] = {"greedy": greedy_receipt(clean_tokens, generated[i].tolist(), free_logits[0], free_logits[i], eos),
                      "forced_tv": tv(forced_logits[i], forced_logits[0]).tolist(),
                      "forced_same_token": (forced_logits[i].argmax(-1) == forced_logits[0].argmax(-1)).tolist(),
                      "read_error": gap, "target_scalar": gain, "dose": float(doses[i]),
                      "protected_read_peak": float(np.linalg.norm(measured[list(PROTECTED)], axis=-1).max())}
    return {"status": "audited", **result, "clean_tokens": clean_tokens, "arms": arms}


def prompt_ids(tokenizer, text):
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :PREFIX + WINDOW]
    if ids.shape[1] != PREFIX + WINDOW:
        raise ValueError("A prompt is shorter than the required prefill window.")
    return ids


def run(checkpoint):
    torch.set_num_threads(2)
    rng = np.random.default_rng(47107)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
    replay = BankReplay(model)
    try:
        start = perf_counter()
        training = []
        for i, text in enumerate(FIT):
            ids = prompt_ids(tokenizer, text)
            clean, program = replay.prefill_read(ids)
            training.append(guard_rows(replay, ids, clean, address(program)))
            print(checkpoint.name, "fit", i, flush=True)
        bank, spectrum = basis_fit(np.concatenate(training), RANK)
        width = bank.shape[1]
        if len(bank) != RANK:
            raise AssertionError("This comparison requires an equally sized random subspace.")
        random_basis = np.linalg.qr(rng.normal(size=(width, RANK)))[0].T
        fit_seconds = perf_counter() - start
        value = rng.normal(size=width)
        value /= np.linalg.norm(value)
        preference = rng.normal(size=width)
        rows = []
        for i, text in enumerate(TEST):
            ids = prompt_ids(tokenizer, text)
            row = evaluate(replay, ids, bank, random_basis, value, preference, tokenizer.eos_token_id)
            rows.append({"prompt": i, "ids": ids[0].tolist(), **row})
            print(checkpoint.name, "test", i, row["status"], flush=True)
    finally:
        replay.close()
    return {"format": "visuaml-qwen-guard-bank-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "transformers": transformers.__version__, "torch": torch.__version__,
            "layer": refinement.LAYER, "head": HEAD, "prefix": PREFIX, "window": WINDOW,
            "fit_prompts": FIT, "test_prompts": TEST, "rank": RANK, "fit_seconds": fit_seconds,
            "fit_singular_values": spectrum, "fit_guard_rows": len(FIT) * FIT_POSITIONS * 2, "basis": bank.tolist(),
            "reference_value": value.tolist(), "value_preference": preference.tolist(),
            "generate_steps": STEPS, "dose": DOSE, "rows": rows,
            "hashes": {Path(f).name: sha256(Path(f).read_bytes()).hexdigest() for f in
                       (__file__, base.__file__, refinement.__file__, read_bench.__file__,
                        constraints.__file__, delta_read_program.__file__, value_guard_geometry.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
