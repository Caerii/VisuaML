"""VisuaML fast-weight synthetic taskbook.

Deterministic, dependency-free fixtures of *unseen* association motifs:

  independent    - disjoint key/value pairs, no shared components
  related        - associations sharing a subject or sharing a value
  conflicting    - same key written twice, resolved by last-write-wins
  repeated       - same fact reinforced N times, plus single-shot controls
  compositional  - two-hop chains probed with a relation path never trained

Every fixture carries frozen source IDs (pinned in ``FROZEN_ID_MANIFEST``),
an explicit train / holdout split, and sha256 digests.  All expected answers
are cross-checked by ``oracle_answer`` - an independent replay interpreter
that never looks at how the fixtures were constructed.

Pure Python (stdlib only), CPU only.  NumPy is optional and used solely by
``to_index_arrays`` for an integer-encoded view of a fixture.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "FixtureError",
    "RELATIONS",
    "FROZEN_ID_MANIFEST",
    "build_taskbook",
    "oracle_answer",
    "verify_taskbook",
    "to_index_arrays",
    "main",
]


class FixtureError(AssertionError):
    """Raised when a fixture fails its own frozen-ID / oracle / digest checks."""


# --------------------------------------------------------------------------
# frozen vocabulary
# --------------------------------------------------------------------------

RELATIONS: Tuple[str, ...] = ("holds", "likes", "owns", "visits")

#: Frozen entity/value index blocks.  Blocks are deliberately sparse so a
#: future motif can be added without shifting any existing ID.
_BLOCKS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "independent": {"entities": (0, 6), "values": (0, 6)},
    "related": {"entities": (8, 11), "values": (8, 14)},
    "conflicting": {"entities": (16, 19), "values": (16, 21)},
    "repeated": {"entities": (24, 27), "values": (24, 27)},
    "compositional": {"heads": (32, 36), "mids": (40, 44), "values": (32, 36)},
}


def _ent(index: int) -> str:
    return "E%03d" % index


def _val(index: int) -> str:
    return "V%03d" % index


def _block(motif: str, key: str, maker) -> List[str]:
    lo, hi = _BLOCKS[motif][key]
    return [maker(i) for i in range(lo, hi)]


#: Pinned source IDs per motif (sorted, unique).  Regeneration must reproduce
#: these exactly; ``verify_taskbook`` fails loudly otherwise.
FROZEN_ID_MANIFEST: Dict[str, Tuple[str, ...]] = {
    "independent": (
        "E000", "E001", "E002", "E003", "E004", "E005",
        "V000", "V001", "V002", "V003", "V004", "V005",
    ),
    "related": (
        "E008", "E009", "E010",
        "V008", "V009", "V010", "V011", "V012", "V013",
    ),
    "conflicting": (
        "E016", "E017", "E018",
        "V016", "V017", "V018", "V019", "V020",
    ),
    "repeated": (
        "E024", "E025", "E026",
        "V024", "V025", "V026",
    ),
    "compositional": (
        "E032", "E033", "E034", "E035",
        "E040", "E041", "E042", "E043",
        "V032", "V033", "V034", "V035",
    ),
}

MOTIFS: Tuple[str, ...] = tuple(FROZEN_ID_MANIFEST)


# --------------------------------------------------------------------------
# record helpers
# --------------------------------------------------------------------------


def _fact(
    step: int,
    subject: str,
    relation: str,
    obj: str,
    *,
    object_type: str = "value",
    repeat_index: int = 0,
    supersedes: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "step": step,
        "subject": subject,
        "relation": relation,
        "object": obj,
        "object_type": object_type,
        "repeat_index": repeat_index,
        "supersedes": supersedes,
    }


def _query(
    motif: str,
    split: str,
    index: int,
    subject: str,
    path: Sequence[str],
    expected: Optional[str],
    *,
    unanswerable: bool = False,
) -> Dict[str, Any]:
    return {
        "query_id": "%s/%s%02d" % (motif, split, index),
        "kind": "direct" if len(path) == 1 else "composed",
        "subject": subject,
        "path": list(path),
        "expected": expected,
        "unanswerable": unanswerable,
    }


# --------------------------------------------------------------------------
# independent oracle (never consults the generators)
# --------------------------------------------------------------------------


def oracle_answer(
    facts: Sequence[Dict[str, Any]], subject: str, path: Sequence[str]
) -> Optional[str]:
    """Replay ``facts`` in step order, then walk ``path`` from ``subject``.

    Last write wins; a missing hop yields ``None`` (unanswerable).
    """
    store: Dict[Tuple[str, str], str] = {}
    for fact in sorted(facts, key=lambda f: f["step"]):
        store[(fact["subject"], fact["relation"])] = fact["object"]
    cursor: Optional[str] = subject
    for relation in path:
        key = (cursor, relation)
        if key not in store:
            return None
        cursor = store[key]
    return cursor


# --------------------------------------------------------------------------
# digests
# --------------------------------------------------------------------------


def _digest(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _source_ids(fixture_body: Dict[str, Any]) -> List[str]:
    seen = set()
    for fact in fixture_body["train"]["facts"]:
        seen.add(fact["subject"])
        seen.add(fact["object"])
    for split in ("probes", "queries"):
        for group in (fixture_body["train"], fixture_body["holdout"]):
            for query in group.get(split, []):
                seen.add(query["subject"])
                if query["expected"] is not None:
                    seen.add(query["expected"])
    return sorted(seen)


def _assemble(
    motif: str,
    description: str,
    policy: Dict[str, Any],
    facts: List[Dict[str, Any]],
    probes: List[Dict[str, Any]],
    holdout: List[Dict[str, Any]],
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "motif": motif,
        "description": description,
        "policy": policy,
        "relations": sorted({f["relation"] for f in facts}),
        "train": {"facts": facts, "probes": probes},
        "holdout": {"queries": holdout},
    }
    body["source_ids"] = _source_ids(body)
    body["stats"] = {
        "n_facts": len(facts),
        "n_unique_keys": len({(f["subject"], f["relation"]) for f in facts}),
        "n_probes": len(probes),
        "n_holdout": len(holdout),
        "n_unanswerable": sum(1 for q in holdout if q["unanswerable"]),
        "n_source_ids": len(body["source_ids"]),
    }
    body["digests"] = {
        "source_ids": _digest(body["source_ids"]),
        "train": _digest(body["train"]),
        "holdout": _digest(body["holdout"]),
        "fixture": _digest(body),
    }
    return body


# --------------------------------------------------------------------------
# motif builders
# --------------------------------------------------------------------------


def _build_independent() -> Dict[str, Any]:
    subs = _block("independent", "entities", _ent)
    vals = _block("independent", "values", _val)
    facts = [_fact(i, subs[i], "holds", vals[i]) for i in range(6)]
    probes = [
        _query("independent", "p", i, subs[i], ["holds"], vals[i]) for i in range(3)
    ]
    holdout = [
        _query("independent", "h", i, subs[3 + i], ["holds"], vals[3 + i])
        for i in range(3)
    ]
    return _assemble(
        "independent",
        "Six disjoint subject/value pairs; no shared subject, relation-value "
        "or value across associations.",
        {"resolution": "unique_key", "shared_components": "none"},
        facts,
        probes,
        holdout,
    )


def _build_related() -> Dict[str, Any]:
    e8, e9, e10 = _block("related", "entities", _ent)
    v = _block("related", "values", _val)  # V008..V013
    facts = [
        _fact(0, e8, "holds", v[0]),
        _fact(1, e8, "likes", v[1]),
        _fact(2, e8, "owns", v[2]),
        _fact(3, e9, "holds", v[3]),
        _fact(4, e10, "holds", v[3]),  # shared value, different subjects
        _fact(5, e9, "likes", v[4]),
        _fact(6, e10, "likes", v[5]),
    ]
    probes = [
        _query("related", "p", 0, e8, ["holds"], v[0]),
        _query("related", "p", 1, e9, ["holds"], v[3]),
    ]
    holdout = [
        _query("related", "h", 0, e8, ["likes"], v[1]),
        _query("related", "h", 1, e8, ["owns"], v[2]),
        _query("related", "h", 2, e10, ["holds"], v[3]),
        _query("related", "h", 3, e9, ["likes"], v[4]),
        _query("related", "h", 4, e10, ["likes"], v[5]),
    ]
    return _assemble(
        "related",
        "Associations overlapping on a subject (E008 across three relations) "
        "and on a value (V011 bound to two subjects); retrieval must key on "
        "the full (subject, relation) pair.",
        {"resolution": "unique_key", "shared_components": "subject,value"},
        facts,
        probes,
        holdout,
    )


def _build_conflicting() -> Dict[str, Any]:
    e16, e17, e18 = _block("conflicting", "entities", _ent)
    v = _block("conflicting", "values", _val)  # V016..V020
    facts = [
        _fact(0, e16, "holds", v[0]),
        _fact(1, e17, "holds", v[2]),
        _fact(2, e18, "holds", v[4]),  # stable control, never overwritten
        _fact(3, e16, "holds", v[1], supersedes=0),
        _fact(4, e17, "holds", v[3], supersedes=1),
    ]
    probes = [_query("conflicting", "p", 0, e18, ["holds"], v[4])]
    holdout = [
        _query("conflicting", "h", 0, e16, ["holds"], v[1]),
        _query("conflicting", "h", 1, e17, ["holds"], v[3]),
    ]
    return _assemble(
        "conflicting",
        "Two keys written twice with different values and one stable control; "
        "the later write is authoritative.",
        {
            "resolution": "last_write_wins",
            "superseded": [
                {"subject": e16, "relation": "holds", "stale": v[0], "fresh": v[1]},
                {"subject": e17, "relation": "holds", "stale": v[2], "fresh": v[3]},
            ],
        },
        facts,
        probes,
        holdout,
    )


def _build_repeated() -> Dict[str, Any]:
    e24, e25, e26 = _block("repeated", "entities", _ent)
    v24, v25, v26 = _block("repeated", "values", _val)
    facts = [
        _fact(0, e24, "holds", v24, repeat_index=0),
        _fact(1, e25, "holds", v25, repeat_index=0),
        _fact(2, e24, "holds", v24, repeat_index=1),
        _fact(3, e26, "holds", v26, repeat_index=0),
        _fact(4, e24, "holds", v24, repeat_index=2),
        _fact(5, e25, "holds", v25, repeat_index=1),
    ]
    probes = [_query("repeated", "p", 0, e24, ["holds"], v24)]
    holdout = [
        _query("repeated", "h", 0, e25, ["holds"], v25),
        _query("repeated", "h", 1, e26, ["holds"], v26),
    ]
    return _assemble(
        "repeated",
        "One fact reinforced three times, one twice, one single-shot control; "
        "repetition changes strength, never the answer.",
        {
            "resolution": "idempotent_rewrite",
            "repetition_counts": {e24: 3, e25: 2, e26: 1},
        },
        facts,
        probes,
        holdout,
    )


def _build_compositional() -> Dict[str, Any]:
    heads = _block("compositional", "heads", _ent)
    mids = _block("compositional", "mids", _ent)
    vals = _block("compositional", "values", _val)
    facts: List[Dict[str, Any]] = []
    for i in range(4):
        facts.append(
            _fact(2 * i, heads[i], "visits", mids[i], object_type="entity")
        )
        facts.append(_fact(2 * i + 1, mids[i], "holds", vals[i]))
    probes = [
        _query("compositional", "p", 0, heads[0], ["visits"], mids[0]),
        _query("compositional", "p", 1, mids[0], ["holds"], vals[0]),
        _query("compositional", "p", 2, heads[0], ["visits", "holds"], vals[0]),
    ]
    holdout = [
        _query("compositional", "h", i - 1, heads[i], ["visits", "holds"], vals[i])
        for i in range(1, 4)
    ]
    holdout.append(
        _query(
            "compositional",
            "h",
            3,
            mids[0],
            ["visits", "holds"],
            None,
            unanswerable=True,
        )
    )
    return _assemble(
        "compositional",
        "Two-hop chains head -visits-> mid -holds-> value.  One worked "
        "composition is shown in training; the remaining paths - and one "
        "dangling path that must abstain - are held out.",
        {"resolution": "path_walk", "hops": 2, "abstain_on_missing_hop": True},
        facts,
        probes,
        holdout,
    )


_BUILDERS = {
    "independent": _build_independent,
    "related": _build_related,
    "conflicting": _build_conflicting,
    "repeated": _build_repeated,
    "compositional": _build_compositional,
}


# --------------------------------------------------------------------------
# assembly + verification
# --------------------------------------------------------------------------


def build_taskbook(verify: bool = True) -> Dict[str, Any]:
    """Build the full taskbook.  Deterministic: no RNG, no clock, no I/O."""
    fixtures = {name: _BUILDERS[name]() for name in MOTIFS}
    taskbook: Dict[str, Any] = {
        "schema": "visuaml.synthetic_taskbook/1",
        "motifs": list(MOTIFS),
        "relations": list(RELATIONS),
        "fixtures": fixtures,
    }
    taskbook["digest"] = _digest(
        {name: fixtures[name]["digests"]["fixture"] for name in MOTIFS}
    )
    if verify:
        verify_taskbook(taskbook)
    return taskbook


def verify_taskbook(taskbook: Dict[str, Any]) -> Dict[str, Any]:
    """Check frozen IDs, oracle agreement, split hygiene and digests."""
    if taskbook.get("schema") != "visuaml.synthetic_taskbook/1":
        raise FixtureError("Unknown taskbook schema.")
    if taskbook.get("motifs") != list(MOTIFS) or taskbook.get("relations") != list(RELATIONS):
        raise FixtureError("Taskbook declares a different motif or relation set.")
    if set(taskbook.get("fixtures", {})) != set(MOTIFS):
        raise FixtureError("Taskbook fixture set does not match the declaration.")
    report: Dict[str, Any] = {}
    for name in MOTIFS:
        fixture = taskbook["fixtures"][name]
        facts = fixture["train"]["facts"]
        probes = fixture["train"]["probes"]
        holdout = fixture["holdout"]["queries"]

        frozen = list(FROZEN_ID_MANIFEST[name])
        if fixture["source_ids"] != frozen:
            raise FixtureError(
                "%s: source IDs drifted from the frozen manifest: %r != %r"
                % (name, fixture["source_ids"], frozen)
            )

        steps = [f["step"] for f in facts]
        if steps != list(range(len(facts))):
            raise FixtureError("%s: fact steps must be 0..n-1, got %r" % (name, steps))

        checked = 0
        for query in probes + holdout:
            got = oracle_answer(facts, query["subject"], query["path"])
            if got != query["expected"]:
                raise FixtureError(
                    "%s: oracle disagrees for %s: %r != %r"
                    % (name, query["query_id"], got, query["expected"])
                )
            if query["unanswerable"] != (query["expected"] is None):
                raise FixtureError(
                    "%s: unanswerable flag mismatch for %s" % (name, query["query_id"])
                )
            checked += 1

        seen_keys = {(q["subject"], tuple(q["path"])) for q in probes}
        for query in holdout:
            key = (query["subject"], tuple(query["path"]))
            if key in seen_keys:
                raise FixtureError(
                    "%s: holdout query %s was already probed during training"
                    % (name, query["query_id"])
                )
        ids = {q["query_id"] for q in probes + holdout}
        if len(ids) != len(probes) + len(holdout):
            raise FixtureError("%s: duplicate query_id" % name)

        recomputed = {k: v for k, v in fixture.items() if k != "digests"}
        if _digest(recomputed) != fixture["digests"]["fixture"]:
            raise FixtureError("%s: fixture digest does not match contents" % name)
        if _digest(fixture["train"]) != fixture["digests"]["train"]:
            raise FixtureError("%s: train digest does not match contents" % name)
        if _digest(fixture["holdout"]) != fixture["digests"]["holdout"]:
            raise FixtureError("%s: holdout digest does not match contents" % name)

        report[name] = {
            "queries_checked": checked,
            "digest": fixture["digests"]["fixture"],
        }

    expected = _digest(
        {n: taskbook["fixtures"][n]["digests"]["fixture"] for n in MOTIFS}
    )
    if taskbook["digest"] != expected:
        raise FixtureError("taskbook digest does not match its fixtures")
    report["taskbook_digest"] = taskbook["digest"]
    return report


# --------------------------------------------------------------------------
# optional integer-encoded view
# --------------------------------------------------------------------------


def to_index_arrays(fixture: Dict[str, Any], use_numpy: bool = True) -> Dict[str, Any]:
    """Integer-encode a fixture's fact stream (NumPy if available, else lists)."""
    symbols = list(fixture["source_ids"])
    sym_index = {s: i for i, s in enumerate(symbols)}
    rel_index = {r: i for i, r in enumerate(fixture["relations"])}
    triples = [
        [sym_index[f["subject"]], rel_index[f["relation"]], sym_index[f["object"]]]
        for f in fixture["train"]["facts"]
    ]
    out: Dict[str, Any] = {
        "symbols": symbols,
        "relations": list(fixture["relations"]),
        "triples": triples,
    }
    if use_numpy:
        try:
            import numpy as np  # CPU only; no device placement anywhere.
        except ImportError:
            return out
        out["triples"] = np.asarray(triples, dtype=np.int64).reshape(len(triples), 3)
    return out


def main() -> None:
    taskbook = build_taskbook(verify=True)
    report = verify_taskbook(taskbook)
    print("motif          facts probes holdout unans  digest")
    for name in MOTIFS:
        stats = taskbook["fixtures"][name]["stats"]
        print(
            "%-14s %5d %6d %7d %5d  %s"
            % (
                name,
                stats["n_facts"],
                stats["n_probes"],
                stats["n_holdout"],
                stats["n_unanswerable"],
                report[name]["digest"][:16],
            )
        )
    print("taskbook digest: %s" % taskbook["digest"])


if __name__ == "__main__":
    main()
