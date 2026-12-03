"""Measure fitted and held-out continuation effects at matched edit norm and gain."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

import bench_qwen_delta_downstream_guards as prior
import bench_qwen_delta_read_program as read_bench
from visuaml.fast_weights import delta_read_program, value_guard_geometry
from visuaml.fast_weights.delta_read_program import compile_delta_reads
from visuaml.fast_weights.value_guard_geometry import FixedValueProjection, max_guarded_value_projection


PROMPTS = (
    "The community theater received a carton of donated costumes before the rehearsal. An assistant "
    "unpacked the coats, wrote the measurements on paper tags, and arranged them by color on a rolling "
    "rack near the door so the cast could sort through them.",
    "A volunteer found several old maps while cleaning the library workroom. She unfolded each sheet "
    "on a wide table, checked the dates below the title, and took a picture of the route that crossed "
    "the foothills before the highway was built.",
    "The workshop set aside a morning to test the new bicycle stands. Two mechanics measured the clearance "
    "near each wheel, tried the locks with their spare keys, and marked the stands that had to be moved "
    "farther away from the loading entrance.",
)
PREFIX, WINDOW = prior.PREFIX, prior.WINDOW
DOSE, MIN_TARGET = prior.DOSE, prior.MIN_TARGET
LAYER, HEAD, PROTECTED = prior.LAYER, prior.HEAD, prior.PROTECTED
FITTED, HELD_OUT, RIVALS = 3, 2, 2
HORIZON = FITTED + HELD_OUT
SCALES = (1., .5, .25)


class Replay:
    """Split one recurrent layer at the edit boundary and read its native suffix."""

    def __init__(self, model):
        self.model = model
        self.layer = model.model.language_model.layers[LAYER].linear_attn
        self.original = self.layer.chunk_gated_delta_rule
        self.layer.chunk_gated_delta_rule = self.split

    def close(self):
        self.layer.chunk_gated_delta_rule = self.original

    def split(self, q, k, v, **kwargs):
        args = (q, k, v, kwargs["g"], kwargs["beta"])
        first, state = torch_recurrent_gated_delta_rule(*(t[:, :PREFIX] for t in args), None, True, True)
        if self.edits is not None:
            before = state[:, HEAD].double()
            state[:, HEAD] += torch.from_numpy(self.edits).float()
            self.doses = np.linalg.norm((state[:, HEAD].double() - before).numpy(), axis=(1, 2))
        tail, last = torch_recurrent_gated_delta_rule(
            *(t[:, PREFIX:] for t in args), state, kwargs["output_final_state"], True)
        self.reads = tail[:, :, HEAD].detach()
        if self.gradient:
            self.leaf = tail[0, :, HEAD].detach().clone().requires_grad_(True)
            self.operands = tuple(t[0, PREFIX:, HEAD].detach().contiguous() for t in args)
            tail = tail.clone()
            tail[0, :, HEAD] = self.leaf
        return torch.cat((first, tail), dim=1), last

    def logits(self, ids, *, edits=None, gradient=False):
        self.edits, self.gradient = edits, gradient
        with torch.set_grad_enabled(gradient):
            return self.model(input_ids=ids, use_cache=False, logits_to_keep=HORIZON).logits


def margins(logits, rivals):
    winners = logits.gather(-1, rivals[:, :1])
    alternatives = logits.gather(-1, rivals[:, 1:])
    return winners - alternatives


def gradient_rows(logits, rivals, leaf):
    scores = margins(logits[:FITTED], rivals[:FITTED]).flatten()
    return np.stack([torch.autograd.grad(score, leaf, retain_graph=i + 1 < len(scores))[0].detach().double().numpy()
                     for i, score in enumerate(scores)])


def output_metrics(output, sham, rivals, audited_read, expected_read, value_ref, dose):
    residual = margins(output.double(), rivals) - margins(sham.double(), rivals)
    tv = (output.double().softmax(-1) - sham.double().softmax(-1)).abs().sum(-1) / 2
    return {"fitted_margin_rms": float(residual[:FITTED].square().mean().sqrt()),
            "held_out_margin_rms": float(residual[FITTED:].square().mean().sqrt()),
            "per_position_margin_delta": residual.tolist(), "token_tv": tv.tolist(),
            "same_top_token": (output.argmax(-1) == sham.argmax(-1)).tolist(),
            "target_scalar": float(audited_read[WINDOW - 1] @ value_ref), "dose": float(dose),
            "protected_peak": float(np.linalg.norm(audited_read[list(PROTECTED)], axis=-1).max()),
            "max_read_error": float(np.max(np.abs(audited_read - expected_read)))}


def evaluate(replay, ids, rng):
    start = perf_counter()
    clean = replay.logits(ids, gradient=True)[0]
    rival_ids = torch.topk(clean.detach(), 1 + RIVALS, dim=-1).indices
    clean_rows = gradient_rows(clean, rival_ids, replay.leaf)
    clean = clean.detach()
    recorded = replay.operands
    keys, values, queries, retention, strengths = read_bench.numpy_operands(recorded)
    program = compile_delta_reads(keys, values, queries, np.arange(1, len(keys) + 1), retention, strengths)
    address = program.influence[WINDOW - 1]
    key, _ = prior.target_direction(address, program.influence[list(PROTECTED)])
    key *= DOSE
    reference = rng.normal(size=values.shape[-1])
    reference /= np.linalg.norm(reference)
    preference = rng.normal(size=len(reference))
    early_jac = program.pullback_edit_value(clean_rows, key)
    cosine = .98 * max_guarded_value_projection(reference, early_jac)
    gain = float((address @ key) * cosine)
    result = {"reference_cosine": cosine, "planned_target": gain, "clean_adjoint_seconds": perf_counter() - start}
    if gain < MIN_TARGET:
        return {"status": "insufficient_target_gain", **result}
    surface = FixedValueProjection(reference, cosine)
    first = surface.guarded_direction(early_jac[:RIVALS], preference)
    multi = surface.guarded_direction(early_jac, preference)

    start = perf_counter()
    edited = replay.logits(ids, edits=np.outer(key, multi)[None], gradient=True)[0]
    refreshed = gradient_rows(edited, rival_ids, replay.leaf)
    if any(not torch.equal(before, after) for before, after in zip(recorded, replay.operands, strict=True)):
        raise AssertionError("A fixed-stream read program requires the same incoming operands after the edit.")
    late_jac = program.pullback_edit_value(refreshed, key)
    residual = (margins(edited.detach().double(), rival_ids) -
                margins(clean.double(), rival_ids))[:FITTED].numpy().ravel()
    result["edited_adjoint_seconds"] = perf_counter() - start
    result["relative_jacobian_change"] = float(np.linalg.norm(late_jac - early_jac) /
                                               max(np.linalg.norm(early_jac), 1e-12))
    stale = surface.correction_candidates(multi, early_jac, residual, SCALES)
    fresh = surface.correction_candidates(multi, late_jac, residual, SCALES)
    candidates = np.vstack((np.zeros_like(reference), first, multi, stale, fresh))
    if (not np.allclose(np.linalg.norm(candidates[1:], axis=1), 1., atol=1e-12, rtol=0.)
            or not np.allclose(candidates[1:] @ reference, cosine, atol=1e-12, rtol=0.)):
        raise AssertionError("A candidate changed the fixed edit budget or target projection.")
    start = perf_counter()
    outputs = replay.logits(ids.expand(len(candidates), -1), edits=key[None, :, None] * candidates[:, None, :]).detach()
    result["native_candidate_seconds"] = perf_counter() - start
    result["sham_max_logit_gap"] = float((outputs[0] - clean).abs().max())
    if result["sham_max_logit_gap"] > 1e-3:
        raise AssertionError("The native candidate sham shifted from the clean linearization.")
    observations = replay.reads.double().numpy()
    options = []
    for i in range(1, len(candidates)):
        predicted = program.edit_shift(key[:, None], candidates[i, None, :])
        metrics = output_metrics(outputs[i], outputs[0], rival_ids, observations[i] - observations[0],
                                 predicted, reference, replay.doses[i])
        if (metrics["max_read_error"] > read_bench.TOL or abs(metrics["target_scalar"] - gain) > 5e-6
                or abs(metrics["dose"] - DOSE) > 1e-5):
            raise AssertionError("Native replay exceeded a matched-read or edit-dose tolerance.")
        options.append(metrics)

    first_metrics, incumbent = options[:2]
    stale_options, fresh_options = options[2:2 + len(SCALES)], options[2 + len(SCALES):]

    def select(metrics):
        choice = min(range(len(metrics)), key=lambda i: metrics[i]["fitted_margin_rms"])
        if metrics[choice]["fitted_margin_rms"] + 1e-6 >= incumbent["fitted_margin_rms"]:
            return incumbent, 0.
        return metrics[choice], SCALES[choice]

    stale_best, stale_scale = select(stale_options)
    fresh_best, fresh_scale = select(fresh_options)
    return {"status": "audited", **result, "rival_ids": rival_ids.tolist(), "stale_scale": stale_scale,
            "fresh_scale": fresh_scale, "stale_candidates": stale_options, "fresh_candidates": fresh_options,
            "arms": {"first_token": first_metrics, "multi_static": incumbent,
                     "stale_correction": stale_best, "fresh_correction": fresh_best}}


def run(checkpoint):
    torch.set_num_threads(2)
    rng = np.random.default_rng(419003)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
    replay = Replay(model)
    rows = []
    try:
        for index, prompt in enumerate(PROMPTS):
            length = PREFIX + WINDOW + HORIZON - 1
            ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[:, :length]
            if ids.shape[1] != length:
                raise ValueError("A test prompt ends before the withheld continuation.")
            row = evaluate(replay, ids, rng)
            rows.append({"prompt": index, "ids": ids[0].tolist(), **row})
            print(checkpoint.name, index, row["status"], flush=True)
    finally:
        replay.close()
    return {"format": "visuaml-qwen-guard-refinement-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "prompts": PROMPTS, "layer": LAYER, "head": HEAD, "dose": DOSE, "fitted_positions": FITTED,
            "held_out_positions": HELD_OUT, "rivals_per_position": RIVALS, "line_search_scales": SCALES,
            "rows": rows, "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                                   (__file__, prior.__file__, read_bench.__file__,
                                    delta_read_program.__file__, value_guard_geometry.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
