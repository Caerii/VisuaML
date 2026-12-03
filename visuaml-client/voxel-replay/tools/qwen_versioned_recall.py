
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
from visuaml.fast_weights.snapshots import StaleSnapshotError, read_snapshot, write_snapshot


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


def portable_roundtrip(path, buffers, identity, tokenizer_id):
    prefix_digest = np.frombuffer(bytes.fromhex(identity["prefix_fingerprint"]), dtype=np.uint8)
    payload = {f"layer.{key}": array for key, array in buffers.items()}
    payload["prefix_digest"] = prefix_digest
    ids = {"checkpoint_id": identity["revision"], "tokenizer_id": tokenizer_id,
           "request_version": identity["version"]}
    size = write_snapshot(path, payload, **ids)
    loaded, _ = read_snapshot(path, **ids)
    if loaded.keys() != payload.keys():
        raise ValueError("Portable snapshot changed its state fields.")
    for key, value in payload.items():
        if loaded[key].dtype != value.dtype or loaded[key].shape != value.shape:
            raise ValueError(f"Portable snapshot changed dtype or shape for {key}.")
        np.testing.assert_array_equal(loaded[key], value)
    try:
        read_snapshot(path, **{**ids, "request_version": identity["version"] - 1})
    except StaleSnapshotError:
        pass
    else:
        raise ValueError("Portable snapshot admitted a stale version.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # The codec exposes verified read-only views. A writable copy keeps the
    # NumPy-to-PyTorch cache transfer safe even if a caller shares CPU storage.
    return {key: loaded[f"layer.{key}"].copy() for key in buffers}, {
        **ids, "prefix_fingerprint": identity["prefix_fingerprint"], "bytes": size,
        "sha256": digest, "rejects_stale_version": True,
    }


def score(exp, cache, prompts, code_ids, country_ids):
    output = {}
    for name, suffix in prompts.items():
        output[name] = exp.generate_exact(suffix, deepcopy(cache), code_ids)
    output["old_country"] = exp.generate_exact(exp.ids("\nThe country is"), deepcopy(cache), country_ids)
    return output


def mixed_cache(exp, neutral, recurrent=None, attention=None):
    result = deepcopy(neutral)
    for i, layer in enumerate(result.layers):
        if i in exp.recurrent:
            donor, fields = recurrent, ("recurrent_states", "conv_states")
        else:
            donor, fields = attention, ("keys", "values")
        if donor is None:
            continue
        for field in fields:
            destination = getattr(layer, field)
            source = getattr(donor.layers[i], field)
            if (destination.shape, destination.dtype, destination.device) != (source.shape, source.dtype, source.device):
                raise ValueError(f"Cache field {i}.{field} has a different shape, dtype, or device.")
            destination.copy_(source)
    return result


def cache_factorial(exp, neutral, older, fresh, prompts, code_ids, country_ids):
    donors = {
        "reset": (None, None),
        "recurrent_only": (fresh, None),
        "attention_only": (None, fresh),
        "both": (fresh, fresh),
        "stale_attention": (fresh, older),
        "stale_recurrent": (older, fresh),
    }
    arms = {
        name: score(exp, mixed_cache(exp, neutral, recurrent, attention), prompts, code_ids, country_ids)
        for name, (recurrent, attention) in donors.items()
    }
    arms["text_retrieval"] = score(exp, fresh, prompts, code_ids, country_ids)
    if arms["both"] != arms["text_retrieval"]:
        raise ValueError("The complete cache copy did not reproduce the source replay.")
    return arms


@torch.no_grad()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    raw = args.output.with_suffix(".npz")
    saved = None
    portable = None
    if not args.cache_factorial:
        with (args.checkpoint / "tokenizer.json").open("rb") as stream:
            tokenizer_id = hashlib.file_digest(stream, "sha256").hexdigest()
    for i, subject in enumerate(SUBJECTS):
        old, new = CODES[i % 4], CODES[(i + 1) % 4]
        # Keeping the current country's context also creates a separate test
        # for preserving an unrelated fact during the recurrent transfer.
        prefixes = [PREFIX.format(code=code, subject=subject) for code in (old, new, "zero zero")]
        prefix_ids = [exp.ids(text) for text in prefixes]
        old_prefix, new_prefix, neutral = prefix_ids
        code_ids, stale_ids, country_ids = [exp.ids(" " + text) for text in (new, old, subject)]
        if len({len(ids) for ids in prefix_ids}) != 1 or len(code_ids) != 2 or len(stale_ids) != 2:
            rows.append({"id": i, "subject": subject, "excluded": "prefix_length_or_answer_tokens"})
            continue
        suffixes = {"immediate": RECALL_SUFFIX, "after_unrelated_text": DISTRACTOR + RECALL_SUFFIX}
        prompts = {key: exp.ids(text) for key, text in suffixes.items()}
        if any(exp.ids(prefix + text) != ids + prompts[key] for prefix, ids in zip(prefixes, prefix_ids, strict=True)
               for key, text in suffixes.items()):
            rows.append({"id": i, "subject": subject, "excluded": "request_boundary"})
            continue
        base = exp.prefill(neutral)
        older = exp.prefill(old_prefix)
        fresh = exp.prefill(new_prefix)
        row = {"id": i, "subject": subject, "old": old, "target": new,
               "expected_token_ids": {"code": code_ids, "stale_code": stale_ids, "old_country": country_ids}}
        if args.cache_factorial:
            row["arms"] = cache_factorial(exp, base, older, fresh, prompts, code_ids, country_ids)
            rows.append(row)
            print("Cache factorial", i, flush=True)
            continue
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
            latest, portable = portable_roundtrip(args.output.with_suffix(".vmsnap"), reloaded,
                                                  identity, tokenizer_id)
            portable["case_id"] = i
        for mode in ("selected", "matrices", "all"):
            start = perf_counter()
            resumed = apply(exp, base, latest, mode)
            arms[mode] = score(exp, resumed, prompts, code_ids, country_ids)
            arms[mode]["wall_seconds"] = perf_counter() - start
        stale = apply(exp, base, store(exp, older), "all")
        arms["stale_recurrent"] = score(exp, stale, prompts, code_ids, country_ids)
        row["arms"] = arms
        rows.append(row)
        print("Versioned recall", i, flush=True)
    if args.cache_factorial:
        return {"checkpoint": args.checkpoint.name, "experiment": "cache_factorial", "rows": rows}
    return {"checkpoint": args.checkpoint.name, "snapshot_sha256": saved,
            "snapshot_bytes": raw.stat().st_size if saved else 0, "portable_snapshot": portable,
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-factorial", action="store_true", help="Cross attention and recurrent cache sources.")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
