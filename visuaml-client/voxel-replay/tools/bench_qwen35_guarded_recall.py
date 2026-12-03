"""Time warm recall with a serial restart on borderline decisions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen35_warm_chunk import compare_readbacks
from bench_qwen_recall_evaluation import timed
from bench_qwen_transfer_gate import all_exact, basis, condition, patch, split_modes, stage_verify
from qwen35_warm_chunk import replay_warm
from trace_qwen_memory_edit import Experiment


GUARD_MARGIN = .50


def guarded_read(exp, cache_for, fixture):
    reads = {}
    margins = []
    for phase, subset in zip(("native", "audit"), split_modes(fixture), strict=True):
        cache = cache_for()
        reads[phase] = {}
        for name, cue in subset["cues"].items():
            gold = fixture["new"][0 if name.endswith("target") else 1]
            out = replay_warm(exp, cue, exp.repeat_cache(cache, 1))
            tokens = []
            for index, expected in enumerate(gold):
                logits = out.logits[0, -1].float()
                values, ids = logits.topk(2)
                leading, runner_up = values.tolist()
                gap = leading - runner_up
                margins.append(gap)
                if gap <= GUARD_MARGIN:
                    # The tentative chunk mutated only its copy of the
                    # cache. Restart the complete verification from the
                    # original receipt state.
                    serial = stage_verify(exp, cache_for, fixture)
                    return dict(serial, fallback=True, fallback_cue=name, fallback_token=index,
                                smallest_warm_gap=min(margins))
                chosen = int(ids[0])
                if index == 0:
                    first_margin = float(logits[expected]) - (runner_up if chosen == expected else leading)
                tokens.append(chosen)
                if index + 1 < len(gold):
                    out = exp.step([[chosen]], out.past_key_values)
            reads[phase][name] = {"exact": tokens == gold, "tokens": tokens, "first_margin": first_margin}
        if not all_exact(reads[phase]):
            break
    reads.setdefault("audit", {})
    return dict(reads, exact=bool(reads["audit"]) and all_exact(reads["audit"]), fallback=False,
                smallest_warm_gap=min(margins))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    source = args.receipt.read_bytes()
    prior = json.loads(source)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if prior["full_attention"] or (prior["checkpoint"], prior["tokenizer_sha256"]) != (
            args.checkpoint.name, tokenizer):
        raise ValueError("Expected the matching hybrid selector checkpoint.")
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    results = []
    for row in prior["results"]:
        if "measurement" not in row:
            continue
        shared, distinct = [condition(exp, prior["wordings"], row["entity"], row["old"], row["new"], archive)
                            for archive in (row["old"], row["archive"])]
        source_caches, recipient = (tuple(exp.prefill(ids) for ids in fixture["prefixes"])
                                    for fixture in (shared, distinct))
        window = distinct["window"]
        raw, left, right, direction, radius = basis(recipient, layers, window)
        _, source_left, source_right, source_direction, _ = basis(source_caches, layers, window)
        writes = {"own": radius * (left @ direction @ right),
                  "direct": radius * (source_left @ source_direction @ source_right)}
        routes = {}
        for route, write in writes.items():
            def cache_for():
                return patch(exp, recipient[0], raw, layers, window, [write])

            checks = {"serial": lambda: stage_verify(exp, cache_for, distinct),
                      "guarded": lambda: guarded_read(exp, cache_for, distinct)}
            order = ("serial", "guarded") if len(results) % 2 == 0 else ("guarded", "serial")
            measured = {mode: timed(exp.device, checks[mode]) for mode in order}
            serial, serial_seconds = measured["serial"]
            actual, seconds = measured["guarded"]
            archived = row["measurement"]["audit"][route]
            if any(serial[phase] != archived[phase] for phase in ("native", "audit")):
                raise RuntimeError(f"Frozen serial replay differs for {row['entity']}/{route}.")
            differences, error = compare_readbacks(serial, actual)
            routes[route] = dict(actual, actual_seconds=seconds, serial_seconds=serial_seconds,
                                 serial_exact=serial["exact"],
                                 token_differences=differences, max_margin_error=error)
        results.append({"entity": row["entity"], "routes": routes})
        print(row["entity"], {route: (arm["fallback"], arm["token_differences"])
                              for route, arm in routes.items()}, flush=True)
    return {"checkpoint": prior["checkpoint"], "device": str(exp.device), "guard_margin": GUARD_MARGIN,
            "source_sha256": sha256(source).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
