"""Test downstream logit guards composed with a Qwen recurrent read program."""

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

import bench_qwen_delta_read_program as read_bench
from visuaml.fast_weights import constraints, delta_read_program
from visuaml.fast_weights.delta_read_program import compile_delta_reads


PROMPTS = (
    "The harbor office kept a handwritten tide chart in a wooden case. On Tuesday an engineer brought "
    "a replacement hinge, set it on a clean towel, and measured the distance between the old screw holes.",
    "To make a herb garden on a balcony, start by checking the hours of sunlight and the strength of the "
    "railing. Select containers with drainage holes and fill them with a light potting mix before planting.",
    "At the edge of the orchard, a narrow trail led to a stone wall. A volunteer followed the trail after "
    "lunch, carrying a field guide and a small bag to collect the bright leaves left by the wind.",
    "The textile museum asked a conservator to study a faded scarf. She placed it under a lamp, photographed "
    "the weave from several angles, and marked the image numbers in a ledger beside her microscope.",
)
LAYER, HEAD = 8, 7
PREFIX, WINDOW = 24, 8
PROTECTED = (0, 1, 4)
DOSE, FD_STEP = .25, .01
MIN_TARGET = 5e-4
REF_STEPS = 2


def target_direction(target, guards):
    norms = np.linalg.norm(guards, axis=1)
    scaled = guards[norms > 1e-10] / norms[norms > 1e-10, None]
    basis, witness = constraints.address_basis(target[None], scaled, rank=1, rtol=1e-9)
    direction = basis[:, 0]
    if target @ direction < 0:
        direction = -direction
    return direction, witness["protected_rank"]


def logits_metrics(clean, edited, frozen, forced_ids):
    clean = clean.double()
    edited = edited.double()
    logchange = edited - clean
    margin_delta = logchange[0, frozen[0]] - logchange[0, frozen[1:]]
    all_margins = logchange[0, frozen[0]] - logchange[0]
    tv = (edited.softmax(-1) - clean.softmax(-1)).abs().sum(dim=-1) / 2
    steps = torch.arange(len(forced_ids))
    return {"fitted_margin_changes": margin_delta[:3].tolist(),
            "unfitted_near_margin_changes": margin_delta[3:].tolist(),
            "max_all_token_margin_change": float(all_margins.abs().max()),
            "token_tv": tv.tolist(), "same_greedy": (clean.argmax(-1) == edited.argmax(-1)).tolist(),
            "forced_reference_nll_change": (clean.log_softmax(-1)[steps, forced_ids]
                                             - edited.log_softmax(-1)[steps, forced_ids]).tolist()}


def plan(capture, ids, runtime, rng):
    start = perf_counter()
    logits = runtime(ids, gradient=True)
    clean = logits[0, -1].detach()
    frozen = torch.topk(clean, 8).indices
    leaf, full = capture["leaf"], capture["raw"]
    read_grads = []
    for j, rival in enumerate(frozen[1:4]):
        objective = logits[0, -1, frozen[0]] - logits[0, -1, rival]
        read_grads.append(torch.autograd.grad(objective, leaf, retain_graph=j < 2)[0].detach().double().numpy())
    k, v, q, a, b = read_bench.numpy_operands(full)
    program = compile_delta_reads(k, v, q, np.arange(1, WINDOW + 1), a, b)
    value = rng.normal(size=v.shape[-1])
    value /= np.linalg.norm(value)
    read_grads = np.stack(read_grads)
    downstream = program.pullback_edit_key(read_grads, value)
    protected = program.influence[list(PROTECTED)]
    target = program.influence[-1]
    local, rank_local = target_direction(target, protected)
    guarded_key, rank_joint = target_direction(target, np.vstack((protected, downstream)))
    guarded_value, value_rank = target_direction(value, program.pullback_edit_value(read_grads, local))
    cosine = float(np.clip(value @ guarded_value, 0., 1.))
    static = {"setup_seconds": perf_counter() - start, "local_rank": rank_local, "joint_key_rank": rank_joint,
              "joint_value_rank": value_rank, "guarded_value_cosine": cosine,
              "local_target_gain": float(DOSE * (target @ local)),
              "key_guarded_target_gain": float(DOSE * (target @ guarded_key)),
              "value_guarded_target_gain": float(DOSE * (target @ local) * cosine)}
    return static, clean, frozen, program, (local, value), (guarded_key, guarded_value), read_grads


def audit_case(ids, control, runtime, rng):
    measures, clean, frozen, program, (local, value), (guarded_key, guarded_value), read_grads = plan(
        control, ids, runtime, rng)
    if min(measures["local_target_gain"], measures["value_guarded_target_gain"]) < MIN_TARGET:
        return {"status": "insufficient_target_gain", **measures}
    cosine = measures["guarded_value_cosine"]
    tangent = rng.normal(size=len(value))
    tangent -= (tangent @ value) * value
    tangent /= np.linalg.norm(tangent)
    rotated_control = cosine * value + np.sqrt(1. - cosine**2) * tangent
    cases = {"sham": (np.zeros_like(local), value), "local_equal_dose": (DOSE * local, value),
             "key_guarded": (DOSE * guarded_key, value), "value_guarded": (DOSE * local, guarded_value),
             "random_matching_rotation": (DOSE * local, rotated_control),
             "local_matched_gain": (DOSE * cosine * local, value),
             "fd_plus": (FD_STEP * local, value), "fd_minus": (-FD_STEP * local, value)}
    sequence = ids
    forced = []
    next_token = clean.argmax()
    with torch.no_grad():
        for n in range(REF_STEPS):
            forced.append(int(next_token))
            sequence = torch.cat((sequence, next_token.reshape(1, 1)), dim=1)
            if n + 1 < REF_STEPS:
                next_token = runtime(sequence)[0, -1].argmax()
        edits = np.stack([key[:, None] * right[None, :] for key, right in cases.values()])
        start = perf_counter()
        native = runtime(sequence.expand(len(cases), -1), edits=edits, keep=1 + REF_STEPS).detach()
        eval_seconds = perf_counter() - start
        traces = control["reads"].double().numpy()
        doses = control["realized_doses"]
    anchor = native[0]
    if float((anchor[0] - clean).abs().max()) > 1e-3:
        raise AssertionError("The verification sham differs from the plan's unedited model.")
    frozen_idx = frozen.tolist()
    fd = (native[-2, 0].double() - native[-1, 0].double()) / (2 * FD_STEP)
    finite_diff = fd[frozen[0]] - fd[frozen[1:4]]
    predicted_diff = program.pullback_edit_key(read_grads, value) @ local
    arm_results = {}
    for i, (name, (key, right)) in enumerate(cases.items()):
        if name in ("sham", "fd_plus", "fd_minus"):
            continue
        observed = traces[i, :WINDOW] - traces[0, :WINDOW]
        predicted = program.edit_shift(key[:, None], right[None, :])
        gap = float(np.max(np.abs(observed - predicted)))
        if gap > read_bench.TOL:
            raise AssertionError("Read-program prediction exceeded the native tolerance at verification.")
        arm_results[name] = {**logits_metrics(anchor, native[i], frozen_idx, forced),
                             "target_change": float(observed[-1] @ value),
                             "protected_read_norm": float(np.linalg.norm(observed[list(PROTECTED)], axis=-1).max()),
                             "max_read_error": gap, "stored_dose": float(doses[i]),
                             "predicted_margin_changes": (program.pullback_edit_key(read_grads, right) @ key).tolist()}
    match = max(abs(arm_results["value_guarded"]["target_change"] - arm_results[name]["target_change"])
                for name in ("local_matched_gain", "random_matching_rotation"))
    if match > 5e-6:
        raise AssertionError("Matched target control did not reproduce the live target gain.")
    return {"status": "audited", **measures, "force_token_ids": forced, "frozen_top_ids": frozen_idx,
            "baseline_top_margins": (anchor[0, frozen[0]] - anchor[0, frozen[1:]]).tolist(),
            "sham_plan_max_gap": float((anchor[0] - clean).abs().max()),
            "fd_predicted_margins": predicted_diff.tolist(), "fd_observed_margins": finite_diff.tolist(),
            "native_batch_seconds": eval_seconds, "matched_target_error": match, "arms": arm_results}


def run(checkpoint):
    torch.set_num_threads(2)
    rng = np.random.default_rng(90317)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
    layer = model.model.language_model.layers[LAYER].linear_attn
    native_kernel = layer.chunk_gated_delta_rule
    control = {}

    def split(q, k, v, **kwargs):
        args = (q, k, v, kwargs["g"], kwargs["beta"])
        first, state = torch_recurrent_gated_delta_rule(*(t[:, :PREFIX] for t in args), None, True, True)
        edits = control.get("edits")
        if edits is not None:
            before = state[:, HEAD].double()
            state[:, HEAD] += torch.from_numpy(edits).float()
            control["realized_doses"] = np.linalg.norm((state[:, HEAD].double() - before).numpy(), axis=(1, 2))
        tail, last = torch_recurrent_gated_delta_rule(
            *(t[:, PREFIX:] for t in args), state, kwargs["output_final_state"], True)
        control["reads"] = tail[:, :, HEAD].detach()
        if control["gradient"]:
            leaf = tail[0, :, HEAD].detach().clone().requires_grad_(True)
            control["leaf"] = leaf
            control["raw"] = tuple(t[0, PREFIX:, HEAD].detach().contiguous() for t in args)
            tail = tail.clone()
            tail[0, :, HEAD] = leaf
        return torch.cat((first, tail), dim=1), last

    def runtime(ids, *, gradient=False, edits=None, keep=1):
        control.clear()
        control.update(gradient=gradient, edits=edits)
        with torch.set_grad_enabled(gradient):
            return model(input_ids=ids, use_cache=False, logits_to_keep=keep).logits

    rows = []
    layer.chunk_gated_delta_rule = split
    try:
        for i, prompt in enumerate(PROMPTS):
            ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[:, :PREFIX + WINDOW]
            if ids.shape[1] != PREFIX + WINDOW:
                raise ValueError("A prompt is shorter than the requested intervention window.")
            result = audit_case(ids, control, runtime, rng)
            rows.append({"prompt": i, "ids": ids[0].tolist(), **result})
            print(checkpoint.name, i, result["status"], flush=True)
    finally:
        layer.chunk_gated_delta_rule = native_kernel
    return {"format": "visuaml-qwen-delta-downstream-guards-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "prompts": PROMPTS, "layer": LAYER, "head": HEAD, "prefix": PREFIX, "window": WINDOW,
            "protected_steps": [i + 1 for i in PROTECTED], "edit_dose": DOSE, "min_target": MIN_TARGET,
            "finite_difference_step": FD_STEP, "rows": rows,
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                       (__file__, read_bench.__file__, delta_read_program.__file__, constraints.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
