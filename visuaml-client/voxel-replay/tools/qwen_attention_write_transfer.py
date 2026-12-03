"""Transport a sparse cache update into fresh contexts, with prompt and lookup controls."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_attention_code_edit import DISTRACTORS, Site, code_records
from qwen_donor_free_attention import readouts, synthesis_cache
from trace_qwen_memory_edit import Experiment


FIXTURES = (
    ("Mexico", "copper ring", "quiet lake", "amber lamp"),
    ("Chile", "paper boat", "round table", "gray wolf"),
    ("Poland", "small garden", "woven basket", "blue glass"),
    ("Finland", "red apple", "winter coat", "sharp pencil"),
    ("Denmark", "open gate", "wooden spoon", "short bridge"),
    ("Iceland", "soft blanket", "plain bread", "empty room"),
)
QUESTIONS = ("\nNotebook code:", "\nArchive code:", "\nThe country is")
CONTEXTS = (
    ("same_offset", "File B.\n", "\nSomeone left a coat beside the stairs."),
    ("shifted_offset", "This transcript comes from a separate session.\n", "\nThe morning train had already left the platform."),
)


def context(exp, fixture, header, distractor):
    country, archive, old, new = fixture
    stem = header + f"Archive code: {archive}.\nNotebook code:"
    tail = f".\nThe country is {country}." + distractor
    texts = (stem + " " + old + tail, stem + " " + new + tail)
    prefixes = tuple(map(exp.ids, texts))
    targets = tuple(exp.ids(" " + value) for value in (old, new, archive, country))
    probes = tuple(map(exp.ids, QUESTIONS))
    start = len(exp.ids(stem))
    if any(len(tokens) != 2 for tokens in targets[:3]) or not targets[-1]:
        return None
    if any(ids[start:start + 2] != expected for ids, expected in zip(prefixes, targets[:2], strict=True)):
        return None
    if any(exp.ids(text + question) != ids + probe for text, ids in zip(texts, prefixes, strict=True)
           for question, probe in zip(QUESTIONS, probes, strict=True)):
        return None
    spans = {"first": slice(start, start + 1), "second": slice(start + 1, start + 2)}
    old_ids, new_ids, archive_ids, country_ids = targets
    return (texts, prefixes, (archive_ids, new_ids), country_ids, probes, spans), old_ids


def unchanged(reads, old):
    return reads["notebook"]["tokens"] == old and reads["archive"]["exact"] and reads["country"]["exact"]


def cache_delta(base, updated, records, spans):
    deltas = []
    for site in records:
        index = (0, site.head, spans[site.region].start)
        attr = site.fields[0]
        deltas.append(getattr(updated.layers[site.layer], attr)[index].float()
                      - getattr(base.layers[site.layer], attr)[index].float())
    return torch.stack(deltas)


def timed(exp, operation):
    if exp.device.type == "cuda":
        torch.cuda.synchronize(exp.device)
    start = perf_counter()
    result = operation()
    if exp.device.type == "cuda":
        torch.cuda.synchronize(exp.device)
    return {"reads": result, "seconds": perf_counter() - start}


@torch.no_grad()
def run(args):
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if source["checkpoint"] != args.checkpoint.name or source["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("Frozen checkpoint or tokenizer mismatch.")
    sites = tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                  for r in source["selected_before_pruning"])
    records = code_records(sites)
    width = source["head_width"]
    exp = Experiment(args.checkpoint, args.device)
    if width != exp.model.config.text_config.head_dim:
        raise ValueError("Frozen footprint head width mismatch.")
    rows = []
    for fixture in FIXTURES:
        country, archive, old, new = fixture
        row = {"fixture": fixture, "contexts": {}}
        rows.append(row)
        initial = context(exp, fixture, "File A.\n", DISTRACTORS[0])
        if initial is None:
            row["excluded"] = "source_tokenization"
            continue
        case, old_ids = initial
        start = perf_counter()
        base, updated = (exp.prefill(tokens) for tokens in case[1])
        if exp.device.type == "cuda":
            torch.cuda.synchronize(exp.device)
        row["source_prefill_seconds"] = perf_counter() - start
        clean = readouts(exp, base, case)
        row["source_clean"] = clean
        if not unchanged(clean, old_ids):
            row["excluded"] = "source_clean_recall"
            continue
        # Store only the sparse update. Fresh contexts start with a newly built cache.
        serialized = cache_delta(base, updated, records, case[-1]).cpu().numpy().astype("<f4", copy=False).tobytes()
        row["update_bytes"] = len(serialized)
        row["update_sha256"] = sha256(serialized).hexdigest()
        delta = torch.from_numpy(np.frombuffer(serialized, dtype="<f4").copy().reshape(len(records), width))
        row["source_edit"] = readouts(exp, synthesis_cache(base, records, case[-1], delta.to(exp.device)), case)
        del base, updated

        for label, header, distractor in CONTEXTS:
            fresh = context(exp, fixture, header, distractor)
            result = {}
            row["contexts"][label] = result
            if fresh is None:
                result["excluded"] = "target_tokenization"
                continue
            target, old_ids = fresh
            result["offset_change"] = target[-1]["first"].start - case[-1]["first"].start
            clean_cache = exp.prefill(target[1][0])
            result["clean"] = readouts(exp, clean_cache, target)
            if not unchanged(result["clean"], old_ids):
                result["excluded"] = "target_clean_recall"
                continue
            result["transport"] = timed(exp, lambda: readouts(
                exp, synthesis_cache(clean_cache, records, target[-1], delta.to(exp.device)), target))
            result["rebuild"] = timed(exp, lambda: readouts(exp, exp.prefill(target[1][1]), target))
            corrected = exp.ids(target[0][0] + f"\nThe new notebook code is {new}.")
            result["correction"] = timed(exp, lambda: readouts(exp, exp.prefill(corrected), target))
            store = {"notebook": new}
            ledger = exp.ids(target[0][0] + f"\nVerified record from the memory store. Notebook code: {store['notebook']}.")
            result["retrieved_record"] = timed(exp, lambda: readouts(exp, exp.prefill(ledger), target))
            if ledger[:len(target[1][0])] == target[1][0]:
                append = ledger[len(target[1][0]):]
                result["retrieved_record_cached"] = timed(exp, lambda: readouts(
                    exp, exp.step([append], exp.repeat_cache(clean_cache, 1)).past_key_values, target))
            result["symbolic_notebook"] = {"value": store["notebook"], "exact": store["notebook"] == new}
        print(country, flush=True)
    return {"checkpoint": args.checkpoint.name, "device": args.device, "tokenizer_sha256": tokenizer_hash,
            "footprint_sha256": sha256(raw).hexdigest(), "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "contexts": CONTEXTS, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
