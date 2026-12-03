"""Compile and test counterfactual read programs on recorded Qwen3.5 operands."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_recurrent_gated_delta_rule

from visuaml.fast_weights import delta_read_program
from visuaml.fast_weights.delta_read_program import compile_delta_reads


TEXTS = (
    "After the final bell, Mara took a folding ruler and a blue notebook to the workshop. She measured the "
    "width of the window, drew a sketch of the frame, and compared the joints with yesterday's markings.",
    "The observatory opened its archive at dawn. An assistant carried a crate of numbered plates upstairs, "
    "logged the time in the register, and asked the new guide to check which cabinet still needed a key.",
)
LAYERS = (0, 8, 16)
HEADS = (0, 7)
PREFIX = 24
STEPS = np.array([1, 2, 4, 5, 6, 8])
PROTECTED = (0, 1, 3)
TARGET = 5
HORIZON = PREFIX + int(STEPS[-1])
DOSE = .25
TOL = 5e-6


def numpy_operands(tensors):
    q, k, v, g, beta = tensors
    keys = l2norm(k, dim=-1, eps=1e-6).double().numpy()
    queries = (l2norm(q, dim=-1, eps=1e-6).float() * (q.shape[-1] ** -.5)).double().numpy()
    return keys, v.double().numpy(), queries, g.float().exp().double().numpy(), beta.double().numpy()


def forward_rank_one(keys, queries, decays, betas, left, right):
    carried = left[..., 0].copy()
    rows = []
    marks = set(STEPS)
    for i, (k, a, b) in enumerate(zip(keys, decays, betas, strict=True), start=1):
        carried = a * (carried - b * (carried @ k)[:, None] * k[None])
        if i in marks:
            rows.append(carried @ queries[i - 1])
    return np.stack(rows, axis=-1)[..., None] * right


def measure(functions, repeats=10):
    times = [[], []]
    for arm in functions:
        arm()
    for index in range(repeats):
        for i in (index % 2, 1 - index % 2):
            start = perf_counter()
            functions[i]()
            times[i].append(perf_counter() - start)
    return tuple(median(t) for t in times)


def plan_edits(program, rng):
    rows = program.influence
    wanted = rows[TARGET]
    span = rows[list(PROTECTED)]
    coefficient, *_ = np.linalg.lstsq(span.T, wanted, rcond=None)
    protected_direction = wanted - span.T @ coefficient
    target_norm, protected_norm = np.linalg.norm(wanted), np.linalg.norm(protected_direction)
    if min(target_norm, protected_norm) * DOSE <= 10 * TOL:
        return None
    value_direction = rng.normal(size=program.offset.shape[1])
    value_direction /= np.linalg.norm(value_direction)
    edit_right = value_direction[None, None, :] * DOSE
    edit_left = np.stack((wanted / target_norm, protected_direction / protected_norm))[..., None]
    return edit_left, edit_right


def audit_head(full, rng):
    raw = tuple(t[PREFIX:] for t in full)
    k, v, q, a, b = numpy_operands(raw)
    program = compile_delta_reads(k, v, q[STEPS - 1], STEPS, a, b)
    early_k, early_v, early_q, early_a, early_b = numpy_operands(full)
    end_program = compile_delta_reads(early_k, early_v, early_q[-1:], [HORIZON], early_a, early_b)
    full_influence = float(np.linalg.norm(end_program.influence[0]))
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        compile_delta_reads(k, v, q[STEPS - 1], STEPS, a, b)
        elapsed.append(perf_counter() - start)
    build = median(elapsed)
    proposal = plan_edits(program, rng)
    _, initial = torch_recurrent_gated_delta_rule(*(t[None, :PREFIX, None] for t in full), None, True, True)
    start_state = initial[0, 0].double().numpy()
    states = np.stack((start_state, start_state + rng.normal(size=start_state.shape) * .02))
    if proposal is not None:
        edit_left, edit_right = proposal
        states = np.concatenate((states, start_state + edit_left @ edit_right))
    batch = tuple(t[None, :, None].expand(len(states), *t[None, :, None].shape[1:]) for t in raw)
    measured, _ = torch_recurrent_gated_delta_rule(*batch, torch.from_numpy(states[:, None]).float(), False, True)
    measured = measured[:, STEPS - 1, 0].double().numpy()
    predicted = program.evaluate(states)
    gap = float(np.max(np.abs(predicted - measured)))
    if gap > TOL:
        raise AssertionError(f"Compiled read differed from the independent FP32 recurrence by {gap:g}.")
    result = {"max_native_read_error": gap, "setup_seconds": build,
              "initial_target_influence": full_influence,
              "suffix_target_influence": float(np.linalg.norm(program.influence[TARGET])),
              "edit_status": "insufficient_influence" if proposal is None else "audited"}
    if proposal is not None:
        shifts = np.linalg.norm(measured[2:] - measured[:1], axis=-1)
        compiled_shifts = np.linalg.norm(program.edit_shift(edit_left, edit_right), axis=-1)
        unknown = sorted(set(range(len(STEPS))) - set(PROTECTED) - {TARGET})
        result["retained_target_fraction"] = float(compiled_shifts[1, TARGET] / compiled_shifts[0, TARGET])
        result["arms"] = {name: {"protected_peak": float(shift[list(PROTECTED)].max()),
                                 "held_out_peak": float(shift[unknown].max()),
                                 "target_shift": float(shift[TARGET])}
                         for name, shift in zip(("unconstrained", "protected"), shifts, strict=True)}
        proposal = (edit_left[1], edit_right[0])
    result["timing"] = []
    for n in (1, 32, 256):
        left = rng.normal(size=(n, k.shape[-1], 1))
        right = rng.normal(size=(n, 1, v.shape[-1]))

        def baseline():
            return forward_rank_one(k, q, a, b, left, right)

        def compiled():
            return program.edit_shift(left, right)

        np.testing.assert_allclose(baseline(), compiled(), atol=1e-12, rtol=0)
        direct, fast = measure((baseline, compiled))
        result["timing"].append({"edit_batch": n, "forward_seconds": direct, "program_seconds": fast,
                                 "setup_seconds": build, "total_speedup_at_20_batches": 20 * direct / (build + 20 * fast)})
    return result, program, start_state, proposal


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(2)
    rng = np.random.default_rng(73217)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32, local_files_only=True).eval()
    rows, live = [], []
    saved = {i: model.model.language_model.layers[i].linear_attn.chunk_gated_delta_rule for i in LAYERS}
    captures = {}

    def wrapper(index):
        def capture(q, k, v, **kwargs):
            output, state = saved[index](q, k, v, **kwargs)
            captures[index] = tuple(x.detach().clone() for x in (q, k, v, kwargs["g"], kwargs["beta"], output))
            return output, state
        return capture

    for index in LAYERS:
        model.model.language_model.layers[index].linear_attn.chunk_gated_delta_rule = wrapper(index)
    try:
        for text_index, text in enumerate(TEXTS):
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[:, :HORIZON]
            if ids.shape[1] != HORIZON:
                raise ValueError("The controlled input is shorter than the read horizon.")
            clean_logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].double()
            clean_captures = captures.copy()
            for layer in LAYERS:
                capture = clean_captures[layer]
                for head in HEADS:
                    raw = tuple(t[0, :, head].contiguous() for t in capture[:-1])
                    measured, program, start_state, proposal = audit_head(raw, rng)
                    clean = capture[-1][0, PREFIX + STEPS - 1, head].double().numpy()
                    clean_gap = float(np.max(np.abs(clean - program.evaluate(start_state))))
                    if clean_gap > TOL:
                        raise AssertionError(f"Compiled clean reads disagree with actual prefill by {clean_gap:g}.")
                    rows.append({"text_index": text_index, "layer": layer, "head": head,
                                 "model_prefill_max_error": clean_gap, **measured})
                    if (layer, head) != (8, 7) or proposal is None:
                        continue
                    left, right = proposal
                    target_layer = model.model.language_model.layers[layer].linear_attn
                    observed = []
                    inject_edit = False

                    def inject(q, k, v, **kwargs):
                        if kwargs["initial_state"] is not None:
                            raise AssertionError("Expected a fresh initial memory in the live control.")
                        args = (q, k, v, kwargs["g"], kwargs["beta"])
                        first, memory = torch_recurrent_gated_delta_rule(
                            *(t[:, :PREFIX] for t in args), None, True, True)
                        if inject_edit:
                            memory[0, head] += torch.from_numpy(left @ right).float()
                        tail, state = torch_recurrent_gated_delta_rule(
                            *(t[:, PREFIX:] for t in args), memory, kwargs["output_final_state"], True)
                        observed.append(tail[0, STEPS - 1, head].double().numpy())
                        return torch.cat((first, tail), dim=1), state

                    target_layer.chunk_gated_delta_rule = inject
                    try:
                        sham = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].double()
                        inject_edit = True
                        edited = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].double()
                    finally:
                        target_layer.chunk_gated_delta_rule = wrapper(layer)
                    actual = observed[1] - observed[0]
                    response_gap = float(np.max(np.abs(actual - program.edit_shift(left, right))))
                    if response_gap > TOL:
                        raise AssertionError("The live Qwen head disagreed with its fixed-stream read program.")
                    live.append({"text_index": text_index, "layer": layer, "head": head, "max_error": response_gap,
                                 "protected_peak": float(np.linalg.norm(actual[list(PROTECTED)], axis=-1).max()),
                                 "target_shift": float(np.linalg.norm(actual[TARGET])),
                                 "next_token_same": bool(edited.argmax() == sham.argmax()),
                                 "next_token_tv": float((edited.softmax(-1) - sham.softmax(-1)).abs().sum() / 2),
                                 "sham_vs_prefill_tv": float((sham.softmax(-1) - clean_logits.softmax(-1)).abs().sum() / 2)})
            print(checkpoint.name, text_index, len(rows), len(live), flush=True)
    finally:
        for index, kernel in saved.items():
            model.model.language_model.layers[index].linear_attn.chunk_gated_delta_rule = kernel
    return {"format": "visuaml-qwen-delta-read-program-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "transformers": transformers.__version__, "torch": torch.__version__,
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "texts": TEXTS,
            "prefix_steps": PREFIX, "steps": STEPS.tolist(),
            "protected_steps": STEPS[list(PROTECTED)].tolist(), "target_step": int(STEPS[TARGET]), "dose": DOSE,
            "tolerance": TOL, "rows": rows, "live": live,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "library_sha256": sha256(Path(delta_read_program.__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = run(args.checkpoint)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
