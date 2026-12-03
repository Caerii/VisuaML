"""Measure how the held-out half-dose prediction misses the full-dose margins."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_qwen_transfer_gate import all_exact, basis, condition, patch, split_modes, stage_verify, token_margins
from bench_qwen_recall_evaluation import timed
from qualify_local_archive_transfer import CausalLM
from qualify_stable_archive_tail import stable_condition
from qwen_attention_code_edit import generate_from_output
from trace_qwen_memory_edit import Experiment


def chunked_verify(exp, cache_for, case):
    outputs = {}
    for mode, fixture in zip(("native", "audit"), split_modes(case), strict=True):
        cache = cache_for()
        reads = {}
        for name, cue in fixture["cues"].items():
            answer = case["new"][0 if name.endswith("target") else 1]
            result = exp.step([cue], exp.repeat_cache(cache, 1))
            reads[name] = generate_from_output(exp, result, answer)[0]
        outputs[mode] = reads
        if not all_exact(reads):
            break
    outputs.setdefault("audit", {})
    return outputs


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    source = args.receipt.read_bytes()
    prior = json.loads(source)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the prospective experiment.")
    if prior["full_attention"]:
        exp = CausalLM(args.checkpoint)
        exp.device = torch.device(args.device)
        exp.model.to(exp.device)
        layers = list(range(exp.model.config.num_hidden_layers))
        prepare = stable_condition
    else:
        exp = Experiment(args.checkpoint, args.device)
        layers = [index for index, kind in enumerate(exp.model.config.text_config.layer_types)
                  if kind == "full_attention"]
        prepare = condition
    rows = []
    for row in prior["results"]:
        prediction = row.get("measurement")
        if prediction is None:
            continue
        shared, distinct = [prepare(exp, prior["wordings"], row["entity"], row["old"], row["new"], archive)
                            for archive in (row["old"], row["archive"])]
        source_caches, recipient_caches = (tuple(exp.prefill(ids) for ids in fixture["prefixes"])
                                           for fixture in (shared, distinct))
        window = distinct["window"]
        original, _, _, _, radius = basis(recipient_caches, layers, window)
        _, left, right, direction, _ = basis(source_caches, layers, window)
        write = radius * (left @ direction @ right)

        def margins(writes):
            cache = patch(exp, recipient_caches[0], original, layers, window, writes)
            return np.concatenate([token_margins(exp, cache, distinct["cues"][name], answer, len(writes))
                                   for name, answer in zip(("target", "archive"), distinct["new"], strict=True)], axis=1)

        replayed = margins([torch.zeros_like(write), prior["probe_dose"] * write])
        np.testing.assert_allclose(replayed, prediction["half_dose_margins"], atol=1e-9, rtol=0.)
        full = margins([write, write])
        np.testing.assert_allclose(full[0], full[1], atol=1e-9, rtol=0.)
        greedy_canonical = all(read["exact"] for read in prediction["audit"]["direct"]["native"].values())

        def full_cache():
            return patch(exp, recipient_caches[0], original, layers, window, [write])

        callbacks = {"serial": lambda: stage_verify(exp, full_cache, distinct),
                     "chunked": lambda: chunked_verify(exp, full_cache, distinct)}
        order = ("serial", "chunked") if len(rows) % 2 == 0 else ("chunked", "serial")
        verify = {name: timed(exp.device, callbacks[name]) for name in order}
        serial, serial_seconds = verify["serial"]
        chunked, chunked_seconds = verify["chunked"]
        native = prediction["audit"]["direct"]
        if any(serial[mode] != native[mode] for mode in ("native", "audit")):
            raise RuntimeError(f"Full serial readback differs from the prospective receipt for {row['entity']}.")
        chunked_exact = bool(chunked["audit"]) and all_exact(chunked["audit"])
        different = []
        margin_differences = []
        for mode in ("native", "audit"):
            for cue in sorted(serial[mode].keys() | chunked[mode].keys()):
                a, b = serial[mode].get(cue), chunked[mode].get(cue)
                if a is None or b is None or a["tokens"] != b["tokens"]:
                    different.append(cue)
                if a is not None and b is not None:
                    margin_differences.append(abs(a["first_margin"] - b["first_margin"]))
        rows.append({"entity": row["entity"], "full_dose_margins": full[0].tolist(),
                     "prediction_error": (full[0] - np.asarray(prediction["predicted_margins"])).tolist(),
                     "strict_full_dose": bool(np.min(full[0]) > 0.), "native_canonical": greedy_canonical,
                     "native_all": native["exact"], "chunked": chunked, "chunked_exact": chunked_exact,
                     "serial_seconds": serial_seconds, "chunked_seconds": chunked_seconds,
                     "different_chunked_readbacks": different,
                     "max_chunked_margin_difference": max(margin_differences, default=None)})
        print(row["entity"], greedy_canonical, flush=True)
    return {"checkpoint": prior["checkpoint"], "device": str(exp.device),
            "source_sha256": sha256(source).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
