
"""Test whether Qwen can carry a versioned code between separate requests."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen_fast_weight_lab import FROZEN_HEADS
from qwen_memory_cases import RECALL_SUFFIX
from trace_qwen_memory_edit import Experiment


CODES = ("red moon", "blue star", "green door", "black bird")
SUBJECTS = ("France", "Japan", "Spain", "Italy", "Germany", "Greece", "Ireland", "Portugal")
DISTRACTOR = "\nThe weather was mild. The meeting ended early. The lamp by the window is still on."
PREFIX = "Notebook code: {code}.\nThe country is {subject}."


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def store(exp, cache):
    return {f"{i}.{name}": getattr(cache.layers[i], name).detach().cpu().float().numpy().copy()
            for i in exp.recurrent for name in ("recurrent_states", "conv_states")}


def apply(exp, cache, buffers, mode):
    result = deepcopy(cache)
    by_layer = {}
    for layer, head in FROZEN_HEADS:
        by_layer.setdefault(layer, []).append(head)
    for layer in exp.recurrent:
        for field in ("recurrent_states", "conv_states"):
            target = getattr(result.layers[layer], field)
            incoming = torch.as_tensor(buffers[f"{layer}.{field}"], dtype=target.dtype, device=target.device)
            if incoming.shape != target.shape:
                raise ValueError("Serialized recurrent state has an unexpected shape.")
            if mode == "all" or (mode == "matrices" and field == "recurrent_states"):
                target.copy_(incoming)
            if mode == "selected" and field == "recurrent_states" and layer in by_layer:
                heads = by_layer[layer]
                target[:, heads] = incoming[:, heads]
    return result


def dump(path, buffers, identity):
    np.savez_compressed(path, metadata=np.asarray(json.dumps(identity, sort_keys=True)), **buffers)
    with path.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return file_hash


def restore(path, expected, fields):
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(archive["metadata"].item()) != expected:
            raise ValueError("Snapshot is stale or bound to a different checkpoint or request.")
        if set(archive.files) != {"metadata", *fields}:
            raise ValueError("Snapshot has missing or unexpected state fields.")
        return {key: archive[key] for key in fields}


def score(exp, cache, prompts, code_ids, country_ids):
    output = {}
    for name, suffix in prompts.items():
        output[name] = exp.generate_exact(suffix, deepcopy(cache), code_ids)
    output["old_country"] = exp.generate_exact(exp.ids("\nThe country is"), deepcopy(cache), country_ids)
    return output


@torch.no_grad()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    raw = args.output.with_suffix(".npz")
    saved = None
    for i, subject in enumerate(SUBJECTS):
        old, new = CODES[i % 4], CODES[(i + 1) % 4]
        old_prefix = exp.ids(PREFIX.format(code=old, subject=subject))
        new_prefix = exp.ids(PREFIX.format(code=new, subject=subject))
        code_ids, country_ids = exp.ids(" " + new), exp.ids(" " + subject)
        # Keeping the current country's context also creates a separate test
        # for preserving an unrelated fact during the recurrent transfer.
        neutral = exp.ids(PREFIX.format(code="zero zero", subject=subject))
        if len({len(old_prefix), len(new_prefix), len(neutral)}) != 1 or len(code_ids) != 2:
            rows.append({"id": i, "subject": subject, "excluded": "prefix_length_or_answer_tokens"})
            continue
        prompts = {
            "immediate": exp.ids(RECALL_SUFFIX),
            "after_unrelated_text": exp.ids(DISTRACTOR + RECALL_SUFFIX),
        }
        expected_text = PREFIX.format(code=new, subject=subject)
        if any(exp.ids(expected_text + text) != new_prefix + prompts[key] for key, text in
               (("immediate", RECALL_SUFFIX), ("after_unrelated_text", DISTRACTOR + RECALL_SUFFIX))):
            rows.append({"id": i, "subject": subject, "excluded": "request_boundary"})
            continue
        base = exp.prefill(neutral)
        older = exp.prefill(old_prefix)
        fresh = exp.prefill(new_prefix)
        latest = store(exp, fresh)
        arms = {
            "reset": score(exp, base, prompts, code_ids, country_ids),
            "stale_prompt": score(exp, older, prompts, code_ids, country_ids),
            "text_retrieval": score(exp, fresh, prompts, code_ids, country_ids),
        }
        if saved is None:
            identity = {"subject": subject, "revision": args.checkpoint.name, "version": 2,
                        "prefix_fingerprint": digest(new_prefix)}
            saved = dump(raw, latest, identity)
            reloaded = restore(raw, identity, latest)
            try:
                restore(raw, {**identity, "version": 1}, latest)
            except ValueError:
                pass
            else:
                raise ValueError("Stale snapshot passed version validation.")
            for key, array in reloaded.items():
                np.testing.assert_array_equal(array, latest[key])
            latest = reloaded
        for mode in ("selected", "matrices", "all"):
            start = perf_counter()
            resumed = apply(exp, base, latest, mode)
            arms[mode] = score(exp, resumed, prompts, code_ids, country_ids)
            arms[mode]["wall_seconds"] = perf_counter() - start
        stale = apply(exp, base, store(exp, older), "all")
        arms["stale_recurrent"] = score(exp, stale, prompts, code_ids, country_ids)
        rows.append({"id": i, "subject": subject, "old": old, "target": new, "arms": arms})
        print("Versioned recall", i, flush=True)
    return {"checkpoint": args.checkpoint.name, "snapshot_sha256": saved,
            "snapshot_bytes": raw.stat().st_size if saved else 0, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
