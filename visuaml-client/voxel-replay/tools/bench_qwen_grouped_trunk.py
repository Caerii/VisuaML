"""Compare selective and full cache expansion after candidate divergence."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import bench_qwen_cache_forks as common
import bench_qwen_segmented_attention as segmented
import qwen35_grouped_trunk as grouped
import qwen35_shared_trunk as shared


WIDTH, LENGTH, EDIT_LAYER, TOL = 8, 256, 20, 2e-3
EXPECTED_GROUPS = (1, 2, 2, 4, 8)


def replay(route, model, prefix, saved, cue, edit, vocab):
    started = perf_counter()
    runner = route(model, prefix, edit_layer=EDIT_LAYER, edit_head=common.HEAD, edit=edit)
    fork_seconds = perf_counter() - started
    row = torch.arange(WIDTH)
    base = int(cue[0, -1])
    token_steps = (cue.expand(WIDTH, -1), *((base + offsets[:, None]) % vocab for offsets in
                   (row.remainder(2), row * 0, row.div(2, rounding_mode="floor").remainder(2), row)))
    logits, states, timings = [], [], []
    for step in token_steps:
        started = perf_counter()
        scores = runner.step(step)
        runtime = perf_counter() - started
        group_count = getattr(runner, "groups", 1 if runner.shared_layers else WIDTH)
        histories = getattr(runner, "histories", [0] * WIDTH)
        if group_count == WIDTH:
            histories = list(range(WIDTH))
        state = segmented.logical_tensors(runner.cache)
        snapshots = {name: value[histories] if name[0] < runner.shared_layers else value.clone()
                     for name, value in state.items()}
        timings.append({"seconds": runtime, "cache_bytes": segmented.owned_bytes(runner.cache, saved),
                        "histories": group_count})
        logits.append(scores)
        states.append(snapshots)
    return {"fork_seconds": fork_seconds, "steps": timings,
            "total_seconds": fork_seconds + sum(s["seconds"] for s in timings)}, logits, states


def audit(a, b):
    comparisons = []
    for x, y, xs, ys in zip(a[1], b[1], a[2], b[2], strict=True):
        matches = int((x.argmax(-1) == y.argmax(-1)).sum())
        logits = common.difference(x, y)
        cache = common.compare_states(xs, ys)
        if matches != WIDTH or not 0 <= max(logits, cache) <= TOL:
            raise AssertionError((matches, logits, cache))
        comparisons.append({"top_token_matches": matches, "max_logit_gap": logits, "max_cache_gap": cache})
    return comparisons


@torch.no_grad()
def run(snapshot):
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.float32, local_files_only=True).eval()
    ids = tokenizer(" ".join(common.HISTORIES * 4), return_tensors="pt", add_special_tokens=False).input_ids[:, :LENGTH]
    prefix = model(input_ids=ids[:, :-common.SUFFIX], use_cache=True, logits_to_keep=1).past_key_values
    saved = common.storage_sizes(prefix)
    untouched = {name: value.clone() for name, value in common.tensors(prefix).items()}
    state = prefix.layers[EDIT_LAYER].recurrent_states
    gen = torch.Generator().manual_seed(36015)
    left = torch.nn.functional.normalize(torch.randn(WIDTH, state.shape[-2], generator=gen), dim=-1)
    right = torch.nn.functional.normalize(torch.randn(WIDTH, state.shape[-1], generator=gen), dim=-1)
    edit = .25 * left[:, :, None] * right[:, None, :]
    runs = []
    for rep in range(2):
        routes = (shared.SharedTrunkReplay, grouped.GroupedTrunkReplay)
        order = routes if rep == 0 else routes[::-1]
        arms = {route: replay(route, model, prefix, saved, ids[:, -common.SUFFIX:], edit,
                              model.config.text_config.vocab_size) for route in order}
        baseline, optimized = (arms[route] for route in routes)
        if tuple(step["histories"] for step in optimized[0]["steps"]) != EXPECTED_GROUPS:
            raise AssertionError("The grouped replay merged or split the wrong histories.")
        runs.append({"baseline": baseline[0], "grouped": optimized[0], "equivalence": audit(baseline, optimized)})
        print(snapshot.name, rep, [step["histories"] for step in optimized[0]["steps"]], flush=True)
    source_error = common.compare_states(common.tensors(prefix), untouched)
    if source_error != 0.:
        raise AssertionError("A replay mutated the source cache.")
    files = (__file__, grouped.__file__, shared.__file__, segmented.__file__, common.__file__)
    return {"format": "visuaml-qwen-grouped-trunk-v1", "checkpoint": snapshot.parent.parent.name,
            "revision": snapshot.name, "device": "cpu", "dtype": "float32", "torch_threads": 2,
            "torch": torch.__version__, "transformers": transformers.__version__, "batch_size": WIDTH,
            "prompt_tokens": LENGTH, "suffix_tokens": common.SUFFIX, "edit_layer": EDIT_LAYER,
            "edit_head": common.HEAD, "tolerance": TOL, "source_max_error": source_error,
            "expected_group_counts": EXPECTED_GROUPS, "runs": runs,
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in files}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf-8")
