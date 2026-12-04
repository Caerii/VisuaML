"""Verify and measure append without materializing a shared Qwen KV prefix."""

from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_cache_forks as previous
import qwen35_cache_fork as forks
import qwen35_segmented_attention as segmented
import qwen35_warm_chunk as warm


BATCH, SUFFIX, REPETITIONS = 8, previous.SUFFIX, 2
TARGET, HEAD = previous.TARGET, previous.HEAD
LENGTHS = (128, 512)
TOL = 2e-3


def logical_tensors(cache):
    state = previous.tensors(cache)
    for i, layer in enumerate(cache.layers):
        if isinstance(layer, segmented.SegmentedAttentionLayer):
            for field, prefix in (("keys", layer.prefix_key), ("values", layer.prefix_value)):
                tail = getattr(layer, field)
                state[i, field] = torch.cat((prefix.expand(tail.shape[0], -1, -1, -1), tail), dim=-2)
    return state


def owned_bytes(cache, sources):
    return sum(b for name, b in previous.storage_sizes(cache).items() if name not in sources)


def owned_attention_bytes(cache, sources):
    tensors = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
               for (_, name), t in previous.tensors(cache).items() if name in ("keys", "values")}
    return sum(b for p, b in tensors.items() if p not in sources)


def candidate(model, layers, base, suffix, edit, sources, split):
    fork = segmented.fork_segmented_qwen35_cache if split else forks.fork_qwen35_cache
    start = perf_counter()
    cache = fork(base, edit_layer=TARGET, edit_head=HEAD, edit=edit)
    fork_seconds = perf_counter() - start
    initial = owned_bytes(cache, sources)
    context = segmented.segmented_attention(model, cache) if split else nullcontext()
    start = perf_counter()
    with context:
        with warm.retained_linear_states(layers, cache, block=False):
            out = model(input_ids=suffix.expand(BATCH, -1), past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
        first = out.logits[:, -1]
        token = first.argmax(-1, keepdim=True)
        after_suffix = owned_bytes(cache, sources)
        tail = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        second = tail.logits[:, -1]
    replay_seconds = perf_counter() - start
    return {"seconds": fork_seconds + replay_seconds, "fork_seconds": fork_seconds,
            "replay_seconds": replay_seconds, "initial_owned_bytes": initial,
            "after_suffix_owned_bytes": after_suffix, "after_two_decisions_bytes": owned_bytes(cache, sources),
            "after_two_decisions_owned_kv_bytes": owned_attention_bytes(cache, sources),
            "first_tokens": token[:, 0].tolist(), "second_tokens": second.argmax(-1).tolist()}, (first, second), cache


def compare(full, partitioned):
    all_result, all_logits, all_cache = full
    split_result, split_logits, split_cache = partitioned
    mask = torch.tensor([a == b for a, b in zip(all_result["first_tokens"], split_result["first_tokens"], strict=True)])
    a_state, b_state = logical_tensors(all_cache), logical_tensors(split_cache)
    cache_gap = max(previous.difference(a_state[key][mask], value[mask]) for key, value in b_state.items()) if mask.any() else None
    return {"first_logit_gap": previous.difference(all_logits[0], split_logits[0]),
            "shared_second_logit_gap": previous.difference(all_logits[1][mask], split_logits[1][mask]) if mask.any() else None,
            "shared_cache_gap": cache_gap, "same_first_tokens": int(mask.sum()),
            "same_two_tokens": sum(m and a == b for m, a, b in zip(
                mask.tolist(), all_result["second_tokens"], split_result["second_tokens"], strict=True))}


def case(model, layers, ids, generator):
    now = perf_counter()
    base = model(input_ids=ids[:, :-SUFFIX], use_cache=True, logits_to_keep=1).past_key_values
    prefix_seconds = perf_counter() - now
    snapshot = {n: t.clone() for n, t in previous.tensors(base).items()}
    sources = previous.storage_sizes(base)
    sample = base.layers[TARGET].recurrent_states[:, HEAD]
    left = torch.nn.functional.normalize(torch.randn(BATCH, sample.shape[-2], generator=generator), dim=1)
    right = torch.nn.functional.normalize(torch.randn(BATCH, sample.shape[-1], generator=generator), dim=1)
    edit = .25 * left[:, :, None] * right[:, None, :]
    rows = []
    for repeat in range(REPETITIONS):
        routes = (True, False) if repeat % 2 else (False, True)
        pair = {}
        for split in routes:
            pair[split] = candidate(model, layers, base, ids[:, -SUFFIX:], edit, sources, split)
        equality = compare(pair[False], pair[True])
        accepted = equality["same_two_tokens"] == BATCH and all(
            0 <= equality[k] <= TOL for k in ("first_logit_gap", "shared_second_logit_gap", "shared_cache_gap"))
        rows.append({"native": pair[False][0], "segmented": pair[True][0], "equivalence": equality,
                     "eligible": accepted})
    source_error = previous.compare_states(previous.tensors(base), snapshot)
    if source_error != 0.:
        raise AssertionError("The segmented branches modified the saved prefix.")
    return {"length": ids.shape[-1], "prefix_seconds": prefix_seconds, "source_bytes": sum(sources.values()),
            "source_max_error": source_error, "runs": rows}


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
        rows.append(case(model, layers, ids[:, :length], generator))
        print(checkpoint.name, length, [row["eligible"] for row in rows[-1]["runs"]], flush=True)
    return {"format": "visuaml-qwen-segmented-attention-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "torch": torch.__version__, "transformers": transformers.__version__,
            "device": "cpu", "dtype": "float32", "batch_size": BATCH, "suffix": SUFFIX, "target_layer": TARGET,
            "head": HEAD, "tolerance": TOL, "prefix_texts": previous.HISTORIES, "rows": rows,
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                       (__file__, segmented.__file__, forks.__file__, warm.__file__, previous.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
