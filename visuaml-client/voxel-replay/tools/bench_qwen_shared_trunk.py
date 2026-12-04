"""Measure causal sharing before a recurrent edit against full-width replay."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_cache_forks as common
import bench_qwen_segmented_attention as segmented_bench
import qwen35_segmented_attention as segmented
import qwen35_shared_trunk as trunk
import qwen35_warm_chunk as warm


WIDTH, LENGTH, HEAD = 8, 256, common.HEAD
CASES = ((8, False), (20, False), (20, True))
TOL = 2e-3


def replay(model, linear, base, saved, tokens, edit_layer, edit, share, divergent):
    start = perf_counter()
    if share:
        runner = trunk.SharedTrunkReplay(model, base, edit_layer=edit_layer, edit_head=HEAD, edit=edit)
        cache = runner.cache
    else:
        cache = segmented.fork_segmented_qwen35_cache(base, edit_layer=edit_layer, edit_head=HEAD, edit=edit)

    def advance(ids):
        if share:
            return runner.step(ids)
        with segmented.segmented_attention(model, cache):
            if ids.shape[1] > 1:
                with warm.retained_linear_states(linear, cache, block=False):
                    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
            return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]

    first = advance(tokens.expand(WIDTH, -1))
    first_seconds = perf_counter() - start
    bytes_at_cue = segmented_bench.owned_bytes(cache, saved)
    greedy = first.argmax(-1, keepdim=True)
    continuation = greedy.clone()
    if divergent:
        continuation = (greedy[:1] + torch.arange(WIDTH)[:, None]) % first.shape[-1]
    start_tail = perf_counter()
    second = advance(continuation)
    seconds = first_seconds + perf_counter() - start_tail
    return (first, second), continuation, cache, {
        "total_seconds": seconds, "cue_seconds": first_seconds,
        "cue_bytes": bytes_at_cue, "continuation_bytes": segmented_bench.owned_bytes(cache, saved),
        "shared_layers_after_continuation": runner.shared_layers if share else 0,
    }


def audit(baseline, shared):
    a, a_tokens, a_cache, _ = baseline
    b, b_tokens, b_cache, _ = shared
    if not torch.equal(a_tokens, b_tokens):
        raise AssertionError("Continuation inputs differ.")
    token_matches = [int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(a, b, strict=True)]
    logit_gap = max(common.difference(x, y) for x, y in zip(a, b, strict=True))
    a_logical = segmented_bench.logical_tensors(a_cache)
    b_logical = segmented_bench.logical_tensors(b_cache)
    cache_gap = max(common.difference(value, b_logical[key].expand_as(value)) for key, value in a_logical.items())
    if token_matches != [WIDTH, WIDTH] or max(logit_gap, cache_gap) > TOL:
        raise AssertionError((token_matches, logit_gap, cache_gap))
    return {"token_matches": token_matches, "max_logit_gap": logit_gap, "max_cache_gap": cache_gap,
            "distinct_continuation_tokens": a_tokens.unique().numel()}


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    linear = [(i, layer.linear_attn) for i, layer in enumerate(model.model.language_model.layers)
              if hasattr(layer, "linear_attn")]
    tokens = tokenizer(" ".join(common.HISTORIES * 4), return_tensors="pt", add_special_tokens=False).input_ids[:, :LENGTH]
    prefix = model(input_ids=tokens[:, :-common.SUFFIX], use_cache=True, logits_to_keep=1).past_key_values
    saved = common.storage_sizes(prefix)
    untouched = {name: tensor.clone() for name, tensor in common.tensors(prefix).items()}
    rows = []
    for case, (edit_layer, divergent) in enumerate(CASES):
        generator = torch.Generator().manual_seed(80214 + edit_layer)
        state = prefix.layers[edit_layer].recurrent_states
        left = torch.nn.functional.normalize(torch.randn(WIDTH, state.shape[-2], generator=generator), dim=-1)
        right = torch.nn.functional.normalize(torch.randn(WIDTH, state.shape[-1], generator=generator), dim=-1)
        edit = .25 * left[:, :, None] * right[:, None, :]
        runs = []
        for repetition in range(2):
            order = (False, True) if (case + repetition) % 2 == 0 else (True, False)
            arms = {share: replay(model, linear, prefix, saved, tokens[:, -common.SUFFIX:], edit_layer,
                                  edit, share, divergent) for share in order}
            runs.append({"baseline": arms[False][3], "shared": arms[True][3],
                         "equivalence": audit(arms[False], arms[True])})
        rows.append({"edit_layer": edit_layer, "forced_divergence": divergent, "runs": runs})
        print(checkpoint.name, edit_layer, divergent, [row["equivalence"] for row in runs], flush=True)
    source_error = common.compare_states(common.tensors(prefix), untouched)
    if source_error != 0.:
        raise AssertionError("A replay mutated the source cache.")
    return {"format": "visuaml-qwen-shared-trunk-v1", "checkpoint": checkpoint.parent.parent.name,
            "revision": checkpoint.name, "device": "cpu", "dtype": "float32", "torch_threads": 2,
            "torch": torch.__version__, "transformers": transformers.__version__, "batch_size": WIDTH,
            "prompt_tokens": LENGTH, "suffix_tokens": common.SUFFIX, "edit_head": HEAD, "tolerance": TOL,
            "source_max_error": source_error, "rows": rows,
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                       (__file__, trunk.__file__, segmented.__file__, segmented_bench.__file__,
                        common.__file__, warm.__file__)}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf-8")
