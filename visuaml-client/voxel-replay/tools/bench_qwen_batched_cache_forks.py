"""Measure batched Qwen counterfactual verification from a borrowed prefix."""

from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_cache_forks as previous
import qwen35_cache_fork as cache_fork
import qwen35_warm_chunk as warm
from qwen35_cache_fork import fork_qwen35_cache


TARGET, HEAD, SUFFIX = previous.TARGET, previous.HEAD, previous.SUFFIX
LENGTHS = (128, 512)
WIDTHS = (4, 8)
REPETITIONS = 2
TOL = 2e-3


def dense_fork(base, edits):
    """Allocate each row directly, with no preliminary deep copy."""
    branch = copy(base)
    branch.layers = [copy(layer) for layer in base.layers]
    for (i, name), tensor in previous.tensors(base).items():
        setattr(branch.layers[i], name, tensor.repeat_interleave(len(edits), dim=0))
    for layer in branch.layers:
        if hasattr(layer, "max_batch_size"):
            layer.max_batch_size = len(edits)
    branch.layers[TARGET].recurrent_states[:, HEAD].add_(edits)
    return branch


def candidate(model, layers, saved, suffix, edits, *, dense, reference_storages):
    start = perf_counter()
    if dense:
        branch = dense_fork(saved, edits)
    else:
        branch = fork_qwen35_cache(saved, edit_layer=TARGET, edit_head=HEAD, edit=edits)
    fork_seconds = perf_counter() - start
    initial_bytes = sum(b for p, b in previous.storage_sizes(branch).items() if p not in reference_storages)
    start = perf_counter()
    with warm.retained_linear_states(layers, branch, block=False):
        out = model(input_ids=suffix.expand(len(edits), -1), past_key_values=branch, use_cache=True, logits_to_keep=1)
    first = out.logits[:, -1]
    token = first.argmax(-1, keepdim=True)
    tail = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    second = tail.logits[:, -1]
    replay_seconds = perf_counter() - start
    appended = sum(b for p, b in previous.storage_sizes(tail.past_key_values).items() if p not in reference_storages)
    return {"fork_seconds": fork_seconds, "replay_seconds": replay_seconds,
            "seconds": fork_seconds + replay_seconds, "initial_owned_bytes": initial_bytes,
            "after_two_decisions_bytes": appended, "first_tokens": token[:, 0].tolist(),
            "second_tokens": second.argmax(-1).tolist()}, (first, second), previous.tensors(tail.past_key_values)


def compare(reference_output, reference_state, output, state, reference_tokens, tokens):
    if reference_state.keys() != state.keys():
        raise AssertionError("The tested caches have different fields.")
    first_gap = previous.difference(reference_output[0], output[0])
    shared = torch.tensor([a == b for a, b in zip(reference_tokens["first_tokens"], tokens["first_tokens"], strict=True)])
    second_gap = previous.difference(reference_output[1][shared], output[1][shared]) if shared.any() else None
    state_gap = (max(previous.difference(reference_state[k][shared], state[k][shared]) for k in state)
                 if shared.any() else None)
    return {"first_logit_gap": first_gap, "shared_second_logit_gap": second_gap, "shared_cache_gap": state_gap,
            "same_first_tokens": int(shared.sum()),
            "same_two_tokens": sum(a and b == c for a, b, c in zip(
                shared.tolist(), reference_tokens["second_tokens"], tokens["second_tokens"], strict=True))}


def aggregate_serial(rows):
    return {"seconds": sum(r["seconds"] for r in rows), "fork_seconds": sum(r["fork_seconds"] for r in rows),
            "replay_seconds": sum(r["replay_seconds"] for r in rows),
            "initial_owned_bytes": sum(r["initial_owned_bytes"] for r in rows),
            "after_two_decisions_bytes": sum(r["after_two_decisions_bytes"] for r in rows),
            "one_live_fork_bytes": max(r["initial_owned_bytes"] for r in rows),
            "one_live_after_decisions_bytes": max(r["after_two_decisions_bytes"] for r in rows),
            "first_tokens": [r["first_tokens"][0] for r in rows],
            "second_tokens": [r["second_tokens"][0] for r in rows]}


def trial(model, layers, base, suffix, edits, repeat, base_storages):
    outcomes = {}
    methods = [("serial", max(WIDTHS)), *((n, size) for size in WIDTHS for n in ("dense", "shared"))]
    offset = repeat % len(methods)
    for name, width in (*methods[offset:], *methods[:offset]):
        if name == "serial":
            serial = [candidate(model, layers, base, suffix, edit[None], dense=False,
                                reference_storages=base_storages) for edit in edits]
        else:
            outcomes[name, width] = candidate(model, layers, base, suffix, edits[:width],
                                              dense=name == "dense", reference_storages=base_storages)
    rows = []
    for width in WIDTHS:
        serial_rows, serial_logits, serial_caches = zip(*serial[:width], strict=True)
        serial_out = tuple(torch.cat(t) for t in zip(*serial_logits, strict=True))
        serial_state = {k: torch.cat([v[k] for v in serial_caches]) for k in serial_caches[0]}
        reference = aggregate_serial(serial_rows)
        dense, dense_logits, dense_state = outcomes["dense", width]
        shared, shared_logits, shared_state = outcomes["shared", width]
        parity = compare(dense_logits, dense_state, shared_logits, shared_state, dense, shared)
        if (parity["same_two_tokens"] != width
                or any(parity[k] != 0. for k in ("first_logit_gap", "shared_second_logit_gap", "shared_cache_gap"))):
            raise AssertionError("Borrowing changed the result of an otherwise identical batch.")
        serial_gap = compare(serial_out, serial_state, shared_logits, shared_state, reference, shared)
        rows.append({"batch_size": width, "repeat": repeat, "serial": reference, "dense": dense, "shared": shared,
                     "shared_vs_dense": parity, "shared_vs_serial": serial_gap})
    return rows


def case(model, layers, ids, generator):
    start = perf_counter()
    saved = model(input_ids=ids[:, :-SUFFIX], use_cache=True, logits_to_keep=1).past_key_values
    prep = perf_counter() - start
    snapshot = {k: t.clone() for k, t in previous.tensors(saved).items()}
    storage = previous.storage_sizes(saved)
    state = saved.layers[TARGET].recurrent_states[:, HEAD]
    left = torch.randn(max(WIDTHS), state.shape[-2], generator=generator)
    right = torch.randn(max(WIDTHS), state.shape[-1], generator=generator)
    edits = .25 * torch.nn.functional.normalize(left, dim=1)[..., None] * torch.nn.functional.normalize(right, dim=1)[:, None]
    rows = [row for r in range(REPETITIONS)
            for row in trial(model, layers, saved, ids[:, -SUFFIX:], edits, r, storage)]
    source_gap = previous.compare_states(previous.tensors(saved), snapshot)
    if source_gap != 0.:
        raise AssertionError("Batched counterfactual branches changed the saved prefix.")
    return {"length": ids.shape[-1], "prefix_seconds": prep, "source_owned_bytes": sum(storage.values()),
            "source_max_error": source_gap, "runs": rows}


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(218791)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    layers = [(i, layer.linear_attn) for i, layer in enumerate(model.model.language_model.layers)
              if hasattr(layer, "linear_attn")]
    ids = tokenizer(" ".join(previous.HISTORIES * 4), add_special_tokens=False, return_tensors="pt").input_ids
    if ids.shape[-1] < max(LENGTHS):
        raise ValueError("The controlled history is shorter than the longest prompt.")
    rows = []
    for length in LENGTHS:
        measured = case(model, layers, ids[:, :length], generator)
        rows.append(measured)
        print(checkpoint.name, length, measured["source_max_error"], flush=True)
    return {"format": "visuaml-qwen-batched-cache-forks-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "float32", "device": "cpu", "target_layer": TARGET, "head": HEAD, "suffix": SUFFIX,
            "tolerance": TOL, "rows": rows,
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest()
                       for p in (__file__, cache_fork.__file__, previous.__file__, warm.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = run(args.checkpoint)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
