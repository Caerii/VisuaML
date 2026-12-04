"""Measure selective cache copies and replay on warmed native Qwen3.5 prefixes."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

import qwen35_cache_fork as cache_fork
import qwen35_warm_chunk as warm
from bench_qwen35_warm_partitions import HISTORIES
from qwen35_cache_fork import fork_qwen35_cache


TARGET, HEAD, SUFFIX, STEPS = 8, 7, 8, 3
LENGTHS = (32, 128, 512)
ROUTES = ("deep_scan", "share_kv_scan", "share_state_scan", "share_state_block")
FIELDS = ("keys", "values", "conv_states", "recurrent_states")
TOL = 2e-3


def tensors(cache):
    return {(i, name): tensor for i, layer in enumerate(cache.layers) for name in FIELDS
            if isinstance(tensor := getattr(layer, name, None), torch.Tensor)}


def storage_sizes(cache):
    return {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
            for tensor in tensors(cache).values()}


def difference(a, b):
    return float((a.double() - b.double()).abs().max())


def compare_states(a, b):
    if a.keys() != b.keys():
        raise AssertionError("Cache tensors do not have the same structure.")
    return max(difference(a[name], b[name]) for name in a)


def decode(model, output):
    ids, logits = [], []
    for i in range(STEPS):
        row = output.logits[:, -1]
        token = row.argmax(-1, keepdim=True)
        ids.append(int(token[0, 0]))
        logits.append(row.detach())
        if i + 1 < STEPS:
            output = model(input_ids=token, past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
    return ids, torch.stack(logits)


def fork(base, edit, route):
    if route == "deep_scan":
        branch = deepcopy(base)
        branch.layers[TARGET].recurrent_states[:, HEAD].add_(edit)
        return branch
    return fork_qwen35_cache(base, edit_layer=TARGET, edit_head=HEAD, edit=edit,
                             share_recurrence=route != "share_kv_scan")


def run_warm(model, layers, saved, suffix, edit, route, base_storages):
    start = perf_counter()
    branch = fork(saved, edit, route)
    fork_seconds = perf_counter() - start
    owned = sum(n for p, n in storage_sizes(branch).items() if p not in base_storages)
    start = perf_counter()
    with warm.retained_linear_states(layers, branch, block=route == "share_state_block"):
        out = model(input_ids=suffix, past_key_values=branch, use_cache=True, logits_to_keep=1)
    suffix_seconds = perf_counter() - start
    # Preserve the cache at the end of the cue as a separate equivalence endpoint.
    state = {k: t.clone() for k, t in tensors(out.past_key_values).items()}
    start = perf_counter()
    tokens, logits = decode(model, out)
    tail_seconds = perf_counter() - start
    return {"fork_seconds": fork_seconds, "suffix_seconds": suffix_seconds, "tail_seconds": tail_seconds,
            "total_seconds": fork_seconds + suffix_seconds + tail_seconds, "owned_bytes": owned,
            "greedy_tokens": tokens}, logits, state


def run_cold(model, layer, ids, edit):
    def split(q, k, v, **kwargs):
        args = q, k, v, kwargs["g"], kwargs["beta"]
        first, state = torch_recurrent_gated_delta_rule(*(t[:, :-SUFFIX] for t in args), None, True, True)
        state[:, HEAD].add_(edit)
        tail, last = torch_recurrent_gated_delta_rule(
            *(t[:, -SUFFIX:] for t in args), state, kwargs["output_final_state"], True)
        return torch.cat((first, tail), dim=1), last

    start = perf_counter()
    with patch.object(layer, "chunk_gated_delta_rule", split):
        output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    prefill = perf_counter() - start
    start = perf_counter()
    ids, rows = decode(model, output)
    tail = perf_counter() - start
    return {"prefill_seconds": prefill, "tail_seconds": tail, "total_seconds": prefill + tail,
            "greedy_tokens": ids}, rows


def case(model, layers, ids, generator):
    timings = []
    for _ in range(2):
        start = perf_counter()
        saved = model(input_ids=ids[:, :-SUFFIX], use_cache=True, logits_to_keep=1).past_key_values
        timings.append(perf_counter() - start)
    prep = median(timings)
    snapshot = {key: t.clone() for key, t in tensors(saved).items()}
    base_storages = storage_sizes(saved)
    state = saved.layers[TARGET].recurrent_states[:, HEAD]
    left = torch.randn(state.shape[:-1], generator=generator)
    right = torch.randn((state.shape[0], state.shape[-1]), generator=generator)
    left, right = left / left.norm(), right / right.norm()
    direction = .25 * left[..., None] * right[:, None, :]
    rows, cold = [], []
    for sign in (1, -1):
        edit = sign * direction
        ref, expected, expected_states = run_warm(model, layers, saved, ids[:, -SUFFIX:], edit,
                                                 "deep_scan", base_storages)
        reference = ref["greedy_tokens"]
        candidates = {name: [] for name in ROUTES}
        for repeat in range(3):
            offset = (repeat + int(sign == -1)) % len(ROUTES)
            for name in (*ROUTES[offset:], *ROUTES[:offset]):
                result, logits, state = run_warm(model, layers, saved, ids[:, -SUFFIX:], edit, name, base_storages)
                gap = difference(logits, expected)
                state_gap = compare_states(state, expected_states)
                if name != "share_state_block" and (gap != 0. or state_gap != 0.):
                    raise AssertionError(f"{name}: selective ownership changed a same-kernel result.")
                if name == "share_state_block" and (gap > TOL or state_gap > TOL):
                    raise AssertionError("Warm block diverged beyond the numerical audit tolerance.")
                candidates[name].append({**result, "max_logit_gap": gap, "max_state_gap": state_gap,
                                         "same_greedy": result["greedy_tokens"] == reference})
        baseline, cold_logits = run_cold(model, dict(layers)[TARGET], ids, edit)
        cold.append({**baseline, "max_logit_gap": difference(cold_logits, expected),
                     "same_greedy": baseline["greedy_tokens"] == reference})
        rows.append({"sign": sign, "reference_tokens": reference, "routes": candidates})
    source_error = compare_states(tensors(saved), snapshot)
    if source_error != 0.:
        raise AssertionError("Forked sibling branches changed the saved prefix.")
    return {"length": ids.shape[1], "prefix_seconds": prep, "base_bytes": sum(base_storages.values()),
            "source_max_error": source_error, "edits": rows, "cold": cold}


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(53147)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    layers = [(i, layer.linear_attn) for i, layer in enumerate(model.model.language_model.layers)
              if hasattr(layer, "linear_attn")]
    ids = tokenizer(" ".join(HISTORIES * 4), add_special_tokens=False, return_tensors="pt").input_ids
    if ids.shape[-1] < max(LENGTHS):
        raise ValueError("The controlled history is shorter than the longest cache benchmark.")
    rows = []
    for length in LENGTHS:
        result = case(model, layers, ids[:, :length], generator)
        rows.append(result)
        print(checkpoint.name, length, result["base_bytes"], result["source_max_error"], flush=True)
    return {"format": "visuaml-qwen-cache-forks-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "float32", "device": "cpu", "target_layer": TARGET, "head": HEAD, "suffix": SUFFIX, "steps": STEPS,
            "tolerance": TOL, "prefix_source": HISTORIES, "rows": rows,
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest()
                       for p in (__file__, cache_fork.__file__, warm.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
