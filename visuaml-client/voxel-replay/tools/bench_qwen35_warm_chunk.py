"""Audit saved-state cue replay and its convolution/recurrent interventions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_recall_evaluation import timed
from bench_qwen_transfer_gate import all_exact, basis, condition, patch, split_modes
from qwen35_warm_chunk import replay_warm
from qwen_attention_code_edit import generate_from_output
from trace_qwen_memory_edit import Experiment


def read_cue(exp, mode, cue, cache):
    if mode == "serial":
        return exp.replay(cue, cache)
    if mode == "cold":
        return exp.step([cue], cache)
    return replay_warm(exp, cue, cache, convolution=mode != "recurrent_only",
                       recurrence=mode != "convolution_only", block=mode != "warm_scan")


def verify(exp, mode, cache_for, fixture):
    results = {}
    for phase, subset in zip(("native", "audit"), split_modes(fixture), strict=True):
        cache = cache_for()
        reads = {}
        for name, cue in subset["cues"].items():
            expected = fixture["new"][0 if name.endswith("target") else 1]
            out = read_cue(exp, mode, cue, exp.repeat_cache(cache, 1))
            reads[name] = generate_from_output(exp, out, expected)[0]
        results[phase] = reads
        if not all_exact(reads):
            break
    results.setdefault("audit", {})
    return dict(results, exact=bool(results["audit"]) and all_exact(results["audit"]))


def compare_readbacks(serial, other):
    differences = 0
    margins = []
    for phase in ("native", "audit"):
        for cue in serial[phase].keys() | other[phase].keys():
            a, b = serial[phase].get(cue), other[phase].get(cue)
            if a is None or b is None or a["tokens"] != b["tokens"]:
                differences += 1
            if a is not None and b is not None:
                margins.append(abs(a["first_margin"] - b["first_margin"]))
    return differences, max(margins, default=None)


def compare_terminal_state(reference, actual):
    def distance(name):
        baseline = [getattr(layer, name, None) for layer in reference.past_key_values.layers]
        candidate = [getattr(layer, name, None) for layer in actual.past_key_values.layers]
        pairs = [(a.float(), b.float()) for a, b in zip(baseline, candidate, strict=True) if a is not None]
        numerator = torch.stack([(a - b).square().sum() for a, b in pairs]).sum().sqrt()
        denominator = torch.stack([a.square().sum() for a, _ in pairs]).sum().sqrt()
        return float(numerator / denominator.clamp_min(1e-20))

    return {"relative_cache_error": {name: distance(name)
                                     for name in ("conv_states", "recurrent_states", "keys", "values")},
            "max_logit_error": float((reference.logits.float() - actual.logits.float()).abs().max())}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    source = args.receipt.read_bytes()
    prior = json.loads(source)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if prior["full_attention"] or (args.checkpoint.name, tokenizer) != (
            prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Expected the matching hybrid selector checkpoint.")
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    results = []
    direct_modes = ("serial", "cold", "convolution_only", "recurrent_only", "warm_scan", "warm_block")
    own_modes = ("serial", "warm_scan", "warm_block")
    for row in prior["results"]:
        if "measurement" not in row:
            continue
        entity, old, new = (row[name] for name in ("entity", "old", "new"))
        shared, distinct = [condition(exp, prior["wordings"], entity, old, new, archive)
                            for archive in (old, row["archive"])]
        source_caches, recipient = (tuple(exp.prefill(ids) for ids in fixture["prefixes"])
                                    for fixture in (shared, distinct))
        window = distinct["window"]
        original, left, right, direction, radius = basis(recipient, layers, window)
        _, source_left, source_right, source_direction, _ = basis(source_caches, layers, window)
        candidates = {"own": radius * (left @ direction @ right),
                      "direct": radius * (source_left @ source_direction @ source_right)}
        result = {"entity": entity, "routes": {}}
        for route, modes in (("direct", direct_modes), ("own", own_modes)):
            def cache_for():
                return patch(exp, recipient[0], original, layers, window, [candidates[route]])

            shift = len(results) % len(modes)
            measured = {mode: timed(exp.device, lambda: verify(exp, mode, cache_for, distinct))
                        for mode in modes[shift:] + modes[:shift]}
            serial = measured["serial"][0]
            archived = row["measurement"]["audit"][route]
            if any(serial[phase] != archived[phase] for phase in ("native", "audit")):
                raise RuntimeError(f"Frozen native output differs for {entity}/{route}.")
            route_rows = {}
            for mode, (reads, seconds) in measured.items():
                differences, max_error = compare_readbacks(serial, reads)
                route_rows[mode] = dict(reads, seconds=seconds, token_differences=differences,
                                        max_margin_error=max_error)
            result["routes"][route] = route_rows

        if len(results) < 2:
            # Sample native state immediately after the cue, before a
            # changed greedy answer could change the state trajectory.
            def direct_cache():
                return patch(exp, recipient[0], original, layers, window, [candidates["direct"]])

            cue = distinct["cues"]["target"]
            reference = read_cue(exp, "serial", cue, direct_cache())
            result["terminal_state"] = {mode: compare_terminal_state(reference, read_cue(exp, mode, cue, direct_cache()))
                                        for mode in direct_modes if mode != "serial"}
        results.append(result)
        print(entity, {key: row["exact"] for key, row in result["routes"]["direct"].items()}, flush=True)
    files = ("bench_qwen35_warm_chunk.py", "qwen35_warm_chunk.py")
    return {"checkpoint": prior["checkpoint"], "device": str(exp.device), "torch": torch.__version__,
            "transformers": transformers.__version__, "source_sha256": sha256(source).hexdigest(),
            "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files},
            "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
