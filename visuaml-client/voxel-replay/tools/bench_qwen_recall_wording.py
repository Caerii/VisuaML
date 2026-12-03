"""Read the same native Qwen cache through different query wordings."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

from qwen_attention_code_edit import (
    ARCHIVE, COUNTRY, DISTRACTORS, HOLDOUT, NOTEBOOK, Site, code_records,
    edited_cache, generate_batch, prepare,
)
from trace_qwen_memory_edit import Experiment


QUESTIONS = {
    "canonical": NOTEBOOK,
    "repeat": "\nRepeat the notebook code exactly:",
    "question": "\nWhat is the notebook code?\nAnswer:",
    "contrast": "\nGive the notebook code instead of the archive code:",
    "archive_guard": ARCHIVE,
    "country_guard": COUNTRY,
}


@torch.inference_mode()
def run(checkpoint, footprint, device):
    torch.set_num_threads(4)
    config = json.loads(footprint.read_bytes())
    tokenizer_hash = sha256((checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (checkpoint.name, tokenizer_hash) != (config["checkpoint"], config["tokenizer_sha256"]):
        raise ValueError("Checkpoint does not match the frozen footprint.")
    sites = tuple(Site(row["layer"], row["head"], row["region"], tuple(row["fields"]))
                  for row in config["selected_before_pruning"])
    records = code_records(sites)
    start = perf_counter()
    exp = Experiment(checkpoint, device)
    loading_seconds = perf_counter() - start
    results = []
    for subject, old, new in HOLDOUT:
        row = {"entity": subject, "old": old, "new": new, "reads": {}}
        results.append(row)
        case = prepare(exp, subject, old, new, DISTRACTORS[1])
        if case is None:
            row["excluded"] = "unaligned cache pair"
            continue
        texts, prefixes, (archive, target), country, _, spans = case
        base, donor = (exp.prefill(prefix) for prefix in prefixes)
        caches = {
            "old": base,
            "corrected_text": donor,
            "transplant": edited_cache(exp, base, donor, [records], spans),
        }
        for name, wording in QUESTIONS.items():
            suffix = exp.ids(wording)
            if any(exp.ids(text + wording) != prefix + suffix
                   for text, prefix in zip(texts, prefixes, strict=True)):
                row["reads"][name] = {"excluded": "unaligned query boundary"}
                continue
            expected = {"archive_guard": archive, "country_guard": country}.get(name, target)
            read = {}
            for arm, cache in caches.items():
                started = perf_counter()
                score = generate_batch(exp, suffix, exp.repeat_cache(cache, 1), expected, 1)[0]
                score["seconds"] = perf_counter() - started
                score["text"] = exp.tokenizer.decode(score["tokens"])
                score["old_value"] = name not in ("archive_guard", "country_guard") and score["tokens"] == archive
                read[arm] = score
            row["reads"][name] = read
        print(subject, flush=True)
    return {
        "checkpoint": checkpoint.name, "tokenizer_sha256": tokenizer_hash,
        "footprint_sha256": sha256(footprint.read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": device, "loading_seconds": loading_seconds,
        "questions": QUESTIONS, "results": results,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run(args.checkpoint, args.footprint, args.device)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
