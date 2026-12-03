"""Longitudinal fresh-request benchmark for a versioned external memory object."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import context
from qwen_donor_free_attention import readouts
from qwen_memory_object import MemoryObject
from qwen_reversible_attention import CAP
from qwen_semantic_memory_confirm import instantiate
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.version_index import SnapshotStore


ABSENT = "no record"
PLACEHOLDER = "blank entry"
SHAPES = (
    ("", "clay bowl", "\nTwo people crossed the courtyard. The door swung shut."),
    ("Warehouse log.\n", "paper hat", "\nThe first train had already left the station."),
    ("", "clay bowl", "\nA clock ticked near the desk. The hallway was quiet."),
)


@dataclass(frozen=True)
class Stream:
    label: str
    left: str
    right: str
    country: str
    original: str
    revision: str
    retained: str
    conflict: str
    republished: str


STREAMS = (
    Stream("talvek", "talvek-cabinet", "talvek-drawer", "Switzerland",
           "amber compass", "coral anchor", "saffron kettle", "granite spoon", "velvet lantern"),
    Stream("mirven", "mirven-cabinet", "mirven-drawer", "Serbia",
           "copper ladder", "ivory feather", "orange ribbon", "crystal handle", "silver basket"),
)


@dataclass(frozen=True)
class Mutation:
    entity: str
    base_revision: int
    value: str | None
    should_commit: bool


@dataclass(frozen=True)
class Query:
    role: str
    entity: str
    version: int
    expected: str | None
    historical: bool = False


def stream_events(spec):
    a, b = spec.left, spec.right
    return (
        Mutation(a, 0, spec.original, True),
        Mutation(b, 0, spec.retained, True),
        Query("initial_acquisition", a, 1, spec.original),
        Mutation(a, 1, spec.revision, True),
        Mutation(a, 1, spec.conflict, False),
        Query("latest_after_conflict", a, 2, spec.revision),
        Query("unrelated_after_update", b, 1, spec.retained),
        Mutation(a, 2, None, True),
        Mutation(a, 2, spec.original, False),
        Query("deleted_after_stale_revival", a, 3, None),
        Query("historical_before_delete", a, 1, spec.original, historical=True),
        Query("unrelated_after_delete", b, 1, spec.retained),
        Mutation(a, 3, spec.republished, True),
        Query("republished", a, 4, spec.republished),
    )


def mutate(store, event):
    """Apply a compare-and-swap in this single-writer evaluation stream."""
    latest = store.at(event.entity, store.tick)
    current = latest.revision if latest else 0
    if event.base_revision != current:
        return {"committed": False, "revision": current, "reason": "stale_base_revision"}
    if event.value is None:
        version = store.tombstone(event.entity)
    else:
        version = store.commit(event.entity, {"notebook_code": event.value})
    return {"committed": True, "revision": version.revision, "digest": version.digest,
            "tombstone": version.tombstone}


def resolve(store, query):
    version = store.revision(query.entity, query.version) if query.historical else store.at(query.entity, store.tick)
    if version is None:
        return None, None
    return version, None if version.tombstone else version.payload["notebook_code"]


def prefix_shapes(spec, query, index):
    """Keep a typed entity label in each prompt and vary the surrounding wording."""
    qualifier = "Historical snapshot" if query.historical else "Independent request"
    for offset in range(len(SHAPES)):
        title, archive, distractor = SHAPES[(index + offset) % len(SHAPES)]
        yield f"{title}{qualifier} for {query.entity}.\n", archive, distractor


def timed_read(exp, tokens, case):
    start = perf_counter()
    with torch.no_grad():
        reads = readouts(exp, exp.prefill(tokens), case)
    return {"reads": reads, "seconds": perf_counter() - start}


def prepare_query(exp, spec, query, position):
    value = query.expected if query.expected is not None else ABSENT
    notes = []
    fallback = None
    chosen = None
    start = perf_counter()
    with torch.no_grad():
        for header, archive, distractor in prefix_shapes(spec, query, position):
            prepared = context(exp, (spec.country, archive, PLACEHOLDER, value), header, distractor)
            check = {"header": header, "archive": archive, "distractor": distractor}
            notes.append(check)
            if prepared is None:
                check["result"] = "tokenization"
                continue
            case, _ = prepared
            text = case[0][0]
            all_codes = (spec.original, spec.revision, spec.retained, spec.conflict, spec.republished)
            if any(code in text for code in all_codes):
                raise AssertionError("Fresh query contains a taught code.")
            base = exp.prefill(case[1][0])
            clean = readouts(exp, base, case)
            check["clean"] = clean
            if fallback is None:
                fallback = case, base, clean
            if not all(clean[k]["exact"] for k in ("archive", "country")):
                check["result"] = "protected_baseline"
                continue
            check["result"] = "selected"
            chosen = case, base, clean
            break
    return chosen, fallback, notes, perf_counter() - start


def annotate(exp, arms, expected, lineage):
    expected_tokens = exp.ids(" " + expected)
    known = {tuple(exp.ids(" " + value)): value for value in lineage}
    for arm in arms.values():
        reads = arm.get("reads")
        if reads is None:
            continue
        got = tuple(reads["notebook"]["tokens"])
        arm["superseded_or_conflicting_code"] = known.get(got) if got != tuple(expected_tokens) else None
        arm["notebook_text"] = exp.tokenizer.decode(got)


def run_query(exp, spec, query, index, store, footprint, tokenizer, records, coordinates, fingerprint):
    lookup = perf_counter()
    version, value = resolve(store, query)
    lookup_time = perf_counter() - lookup
    if (version.revision if version else 0, value) != (query.version, query.expected):
        raise AssertionError("The versioned dictionary disagrees with the independently authored expectation.")
    chosen, fallback, screen, screen_seconds = prepare_query(exp, spec, query, index)
    target = value if value is not None else ABSENT
    answer = {"entity": query.entity, "role": query.role, "revision": query.version, "historical": query.historical,
              "expected": query.expected, "resolved_tombstone": bool(version and version.tombstone),
              "screen": screen, "screen_seconds": screen_seconds, "native_eligible": chosen is not None,
              "dictionary": {"value": value, "exact": value == query.expected, "seconds": lookup_time}, "arms": {}}
    if fallback is None:
        return answer
    case, base, clean = chosen or fallback
    answer["query_prefix"] = case[0][0]
    answer["arms"]["unassisted"] = {"reads": clean}
    if chosen is not None:
        memory = MemoryObject(query.entity, "notebook_code", query.version, exp.checkpoint_id, tokenizer,
                              fingerprint, tuple(case[2][1]), target, coordinates, footprint["head_width"],
                              store.head_digest, version.digest, CAP)
        result, active = instantiate(exp, memory, case, base, records, tokenizer)
        answer["arms"]["semantic"] = result
        answer["semantic_object_id"] = memory.object_id
        answer["active_state"] = readouts(exp, active, case)
    else:
        answer["arms"]["semantic"] = {"committed": False, "reason": "protected_baseline"}
    answer["arms"]["retrieval_reconstruction"] = timed_read(exp, case[1][1], case)
    evidence = (f"\nVerified registry entry for {query.entity}, revision {query.version}. "
                + (f"Notebook code: {value}." if value is not None else "The notebook code was deleted. Notebook code: no record."))
    answer["arms"]["retrieval_append"] = timed_read(exp, exp.ids(case[0][0] + evidence), case)
    annotate(exp, answer["arms"], target, (spec.original, spec.revision, spec.conflict, spec.retained, spec.republished))
    return answer


def run(args):
    raw = args.footprint.read_bytes()
    footprint = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (footprint["checkpoint"], footprint["tokenizer_sha256"]):
        raise ValueError("Model identity differs from the tested footprint.")
    sites = tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                  for r in footprint["selected_before_pruning"])
    records = code_records(sites)
    slots = tuple((s.layer, s.head, s.region, s.fields[0]) for s in records)
    exp = Experiment(args.checkpoint, args.device)
    exp.checkpoint_id = args.checkpoint.name
    exp.model.requires_grad_(False)
    fingerprint = sha256(raw).hexdigest()
    output = {"checkpoint": exp.checkpoint_id, "tokenizer_sha256": tokenizer, "footprint_sha256": fingerprint,
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "fresh_request_cache_reuse": False,
              "streams": []}
    for spec in STREAMS:
        entry = {"stream": spec.label, "mutations": [], "queries": []}
        output["streams"].append(entry)
        store = SnapshotStore()
        for event in stream_events(spec):
            if isinstance(event, Mutation):
                before = store.head_digest
                start = perf_counter()
                outcome = mutate(store, event)
                outcome["seconds"] = perf_counter() - start
                if outcome["committed"] != event.should_commit or (not event.should_commit and store.head_digest != before):
                    raise AssertionError("Mutation violated its precedence contract.")
                entry["mutations"].append({**vars(event), **outcome})
            else:
                row = run_query(exp, spec, event, len(entry["queries"]), store, footprint, tokenizer, records, slots, fingerprint)
                entry["queries"].append(row)
                print(spec.label, event.role, row["native_eligible"],
                      row["arms"].get("semantic", {}).get("committed"), flush=True)
                temporary = args.output.with_suffix(".next.json")
                temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
                temporary.replace(args.output)
        archive = store.to_json()
        restored = SnapshotStore.replay(archive)
        assert restored.verify() and restored.head_digest == store.head_digest
        entry["ledger"] = json.loads(archive)
        entry["ledger_replay_verified"] = True
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
