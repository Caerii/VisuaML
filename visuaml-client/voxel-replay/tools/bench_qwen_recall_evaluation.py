"""Measure grouped screening and exact early-exit verification on native caches."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

from bench_qwen2b_selective_matrix_write import TEST_CASES, TRAIN_DISTRACTOR, apply_plans, candidate_plans
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_probe_batch import grouped_probes, serial_probes, verified_candidates
from trace_qwen_memory_edit import Experiment


def timed(device, call):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = call()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, perf_counter() - start


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the distractor-order run.")
    exp = Experiment(args.checkpoint, args.device)
    available = candidate_plans(exp.recurrent)
    plans = {name: available[name] for name in prior["plans"]}
    names = tuple(plans)
    if names[0] != "old" or json.loads(json.dumps(plans)) != prior["plans"]:
        raise ValueError("Expected the original cache write policies and old baseline.")
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    queries = {name: exp.ids(text) for name, text in matched_queries(exp).items()}
    rows = []
    for entity, old_value, new_value in TEST_CASES:
        case = shifted_prepare(exp, entity, old_value, new_value, TRAIN_DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Case alignment changed for {entity}.")
        texts, _, (old, new), country, (_, archive, country_q), spans = case
        prefixes = [exp.ids(text.removesuffix(TRAIN_DISTRACTOR)) for text in texts]
        cut = spans["code"].stop
        suffix = prefixes[0][cut:]
        if suffix != prefixes[1][cut:]:
            raise RuntimeError("The post-code tokens must match.")
        base, donor = (exp.prefill(prefix[:cut]) for prefix in prefixes)
        clean = exp.replay(suffix, apply_plans(exp, base, donor, layers, plans), len(names)).past_key_values
        for context in ("AB", "BA"):
            cache = exp.replay(prior["appended_tokens"][context], exp.repeat_cache(clean, 1),
                               len(names)).past_key_values
            targets = (("question", queries["question"], new), ("completion", queries["completion"], new))
            guards = (("archive", archive, old), ("country", country_q, country))
            probes = (*targets, *guards)
            methods = {"serial": serial_probes, "grouped": grouped_probes}
            if not rows:
                for fn in methods.values():
                    fn(exp, cache, probes, len(names))
            call_order = ("serial", "grouped") if len(rows) % 2 == 0 else ("grouped", "serial")
            measured = {name: timed(exp.device, lambda: methods[name](exp, cache, probes, len(names)))
                        for name in call_order}
            serial, serial_seconds = measured["serial"]
            grouped, grouped_seconds = measured["grouped"]
            indices = set(range(1, len(names)))
            required = {label: (indices if serial[label][0]["exact"] else set()) for label, _, _ in guards}

            def accepted(output):
                return tuple(i for i in sorted(indices) if all(output[label][i]["exact"] for label, _, _ in targets)
                             and all(i not in required[label] or output[label][i]["exact"] for label, _, _ in guards))

            (verified, executed), verify_seconds = timed(exp.device, lambda: verified_candidates(
                exp, cache, targets, guards, len(names), indices, required
            ))
            if verified != accepted(serial):
                raise RuntimeError(f"Early verification disagrees with exhaustive native checks for {entity}/{context}.")
            mismatches = [{"policy": names[i], "probe": label, "serial": a, "grouped": b}
                          for label, _, _ in probes
                          for i, (a, b) in enumerate(zip(serial[label], grouped[label], strict=True))
                          if a != b]
            rows.append({"entity": entity, "context": context, "serial_seconds": serial_seconds,
                         "grouped_seconds": grouped_seconds, "verify_seconds": verify_seconds,
                         "verify_probes": executed, "native_accepted": [names[i] for i in verified],
                         "grouped_accepted": [names[i] for i in accepted(grouped)], "mismatches": mismatches})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "candidates": names, "probes": 4, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
