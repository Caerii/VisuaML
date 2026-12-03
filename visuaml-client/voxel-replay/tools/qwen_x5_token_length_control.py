"""Separate native footprint coverage from retrieval on longer answers."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import torch

from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import context
from qwen_donor_free_attention import readouts
from qwen_lifelong_memory_x5 import (
    ABSENT, PLACEHOLDER, STREAMS, Mutation, mutate, prefix_shapes, run_query, stream_events, timed_read,
)
from qwen_memory_object import MemoryObject
from qwen_reversible_attention import CAP
from qwen_semantic_memory_confirm import instantiate
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.version_index import SnapshotStore


def variable_length_request(exp, stream, query, index, records, coordinates, tokenizer, fingerprint, width, revision, head):
    """Keep a two-token cache field while independently sizing the output sequence."""
    expected = exp.ids(" " + query.expected)
    fallback, selected = None, None
    screen = []
    for start, archive, distractor in prefix_shapes(stream, query, index):
        prepared = context(exp, (stream.country, archive, PLACEHOLDER, ABSENT), start, distractor)
        if prepared is None:
            screen.append({"header": start, "excluded": "tokenization"})
            continue
        case, _ = prepared
        prefix = case[0][0]
        rebuilt = prefix.replace(f"Notebook code: {PLACEHOLDER}.", f"Notebook code: {query.expected}.", 1)
        bound = ((prefix, rebuilt), (case[1][0], exp.ids(rebuilt)), (case[2][0], expected), *case[3:])
        with torch.no_grad():
            base = exp.prefill(bound[1][0])
        clean = readouts(exp, base, bound)
        eligible = all(clean[key]["exact"] for key in ("archive", "country"))
        screen.append({"prefix": prefix, "clean": clean, "eligible": eligible})
        if fallback is None:
            fallback = prefix, bound
        if eligible:
            selected = prefix, bound, base
            break
    if fallback is None:
        return {"expected": query.expected, "answer_tokens": len(expected), "screen": screen,
                "excluded": "tokenization"}
    prefix, bound = selected[:2] if selected else fallback
    evidence = f"\nVerified registry entry for {query.entity}, revision {query.version}. Notebook code: {query.expected}."
    result = {"expected": query.expected, "answer_tokens": len(expected), "prefix": prefix, "screen": screen}
    if selected:
        memory = MemoryObject(query.entity, "notebook_code", query.version, exp.checkpoint_id, tokenizer,
                              fingerprint, tuple(expected), query.expected, coordinates, width,
                              head, revision.digest, CAP)
        result["semantic"], _ = instantiate(exp, memory, bound, selected[2], records, tokenizer)
    result["retrieval_reconstruction"] = timed_read(exp, bound[1][1], bound)
    result["retrieval_append"] = timed_read(exp, exp.ids(prefix + evidence), bound)
    return result


def run(args):
    receipt = json.loads(args.primary.read_bytes())
    raw = args.footprint.read_bytes()
    fingerprint = sha256(raw).hexdigest()
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (receipt["checkpoint"], receipt["tokenizer_sha256"], receipt["footprint_sha256"]) != (
            args.checkpoint.name, tokenizer, fingerprint):
        raise ValueError("Control configuration differs from the primary run.")
    exp = Experiment(args.checkpoint, args.device)
    exp.checkpoint_id = args.checkpoint.name
    exp.model.requires_grad_(False)
    first = STREAMS[0]
    words = exp.ids(" " + first.retained)
    if len(words) == 2 or len(exp.ids(" golden kettle")) != 2:
        raise ValueError("Unexpected tokenizer boundary in the planned control.")
    data = {"primary_checkpoint": args.checkpoint.name, "original_tokens": len(words),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "original_retention_queries": [], "two_token_control": [], "replacement": "golden kettle"}
    footprint = json.loads(raw)
    sites = tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                  for r in footprint["selected_before_pruning"])
    records = code_records(sites)
    coordinates = tuple((v.layer, v.head, v.region, v.fields[0]) for v in records)
    historical_store = SnapshotStore()
    index = 0
    for event in stream_events(first):
        if isinstance(event, Mutation):
            mutate(historical_store, event)
        else:
            if event.role.startswith("unrelated_"):
                revision = historical_store.revision(event.entity, event.version)
                original = variable_length_request(exp, first, event, index, records, coordinates, tokenizer,
                                                   fingerprint, footprint["head_width"], revision, historical_store.head_digest)
                data["original_retention_queries"].append({"role": event.role, **original})
                print("four tokens", event.role, original.get("semantic", {}).get("committed"), flush=True)
            index += 1
    sibling = replace(first, retained=data["replacement"])
    store = SnapshotStore()
    index = 0
    for event in stream_events(sibling):
        if isinstance(event, Mutation):
            outcome = mutate(store, event)
            assert outcome["committed"] == event.should_commit
        else:
            if event.role.startswith("unrelated_"):
                row = run_query(exp, sibling, event, index, store, footprint, tokenizer, records, coordinates, fingerprint)
                data["two_token_control"].append(row)
                print(event.role, row["native_eligible"], row["arms"].get("semantic", {}).get("committed"), flush=True)
            index += 1
    return data


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "primary", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
