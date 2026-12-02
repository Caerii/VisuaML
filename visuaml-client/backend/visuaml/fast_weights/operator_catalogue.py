"""VisuaML fast-weight catalogue index.

A dependency-free (standard library only) index over operator and motif
entries.  It provides:

* exact *typed* filters (``1`` never matches ``True``, ``1.0`` never
  matches ``1``);
* alignment metadata describing axes, layout and byte alignment;
* deterministic evidence hashes (SHA-256 over a canonical encoding);
* immutable, content-addressed versioning (every mutation returns a new
  index with a new ``revision_id``);
* cached pairwise similarity scoring (per-index LRU cache).

Nothing here starts a service, touches a GPU or imports a third-party
package.
"""

from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Iterator, Mapping, Optional, Sequence, Tuple

__all__ = [
    "SCHEMA_VERSION",
    "Alignment",
    "CatalogueEntry",
    "CatalogueIndex",
    "EMPTY_INDEX",
    "canonical_encode",
    "evidence_hash",
]

SCHEMA_VERSION = 1

#: Kinds accepted by the catalogue.
KINDS = ("operator", "motif")

EntryKey = Tuple[str, int]


# --------------------------------------------------------------------------
# canonical encoding / hashing
# --------------------------------------------------------------------------
def canonical_encode(value: Any) -> Any:
    """Return a JSON-safe, type-tagged, order-stable projection of *value*.

    The type tag is part of the encoding, so ``True``/``1`` and ``1``/``1.0``
    hash differently.  Only plain data is accepted; anything else raises
    ``TypeError`` so that unhashable evidence fails loudly instead of
    silently producing an unstable digest.
    """
    if value is None:
        return ["null", None]
    if isinstance(value, bool):  # before int: bool is an int subclass
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        return ["float", repr(value)]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (bytes, bytearray)):
        return ["bytes", bytes(value).hex()]
    if isinstance(value, Mapping):
        if not all(type(k) is str for k in value):
            raise TypeError("evidence mappings require string keys")
        items = sorted(
            ((str(k), canonical_encode(v)) for k, v in value.items()),
            key=lambda kv: kv[0],
        )
        if len({k for k, _ in items}) != len(items):
            raise ValueError("mapping has colliding string keys")
        return ["map", [[k, v] for k, v in items]]
    if isinstance(value, (list, tuple)):
        return ["seq", [canonical_encode(v) for v in value]]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted((json.dumps(canonical_encode(v)) for v in value))]
    raise TypeError(f"non-canonical evidence value of type {type(value).__name__!r}")


def _digest(value: Any) -> str:
    blob = json.dumps(canonical_encode(value), separators=(",", ":"), sort_keys=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evidence_hash(evidence: Mapping[str, Any]) -> str:
    """Stable SHA-256 of an evidence mapping (prefixed with the schema)."""
    return _digest({"schema": SCHEMA_VERSION, "evidence": dict(evidence)})


class _FrozenMap(tuple):
    pass


class _FrozenSet(frozenset):
    pass


def _freeze(value: Any) -> Any:
    """Recursively freeze evidence while preserving its container type."""
    if isinstance(value, (_FrozenMap, _FrozenSet)):
        return value
    if isinstance(value, Mapping):
        if not all(type(k) is str for k in value):
            raise TypeError("evidence mappings require string keys")
        return _FrozenMap((key, _freeze(v)) for key, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return _FrozenSet(_freeze(v) for v in value)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return value


def _thaw(value: Any, *, hashable: bool = False) -> Any:
    if isinstance(value, _FrozenMap):
        return {k: _thaw(v) for k, v in value}
    if isinstance(value, _FrozenSet):
        return frozenset(_thaw(v, hashable=True) for v in value)
    if isinstance(value, tuple):
        items = tuple(_thaw(v, hashable=hashable) for v in value)
        return items if hashable else list(items)
    return value


# --------------------------------------------------------------------------
# alignment metadata
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Alignment:
    """Layout / alignment metadata for an entry's primary tensor slot."""

    axes: Tuple[str, ...] = ()
    shape: Tuple[int, ...] = ()
    dtype: str = "unknown"
    layout: str = "row_major"
    element_bytes: int = 0
    alignment_bytes: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", tuple(str(a) for a in self.axes))
        object.__setattr__(self, "shape", tuple(int(s) for s in self.shape))
        if len(self.axes) != len(self.shape):
            raise ValueError("axes and shape must have the same rank")
        if any(s < 0 for s in self.shape):
            raise ValueError("shape dimensions must be non-negative")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("axis names must be unique")
        if int(self.element_bytes) < 0:
            raise ValueError("element_bytes must be non-negative")
        ab = int(self.alignment_bytes)
        if ab < 1 or (ab & (ab - 1)):
            raise ValueError("alignment_bytes must be a power of two >= 1")
        object.__setattr__(self, "element_bytes", int(self.element_bytes))
        object.__setattr__(self, "alignment_bytes", ab)
        object.__setattr__(self, "dtype", str(self.dtype))
        object.__setattr__(self, "layout", str(self.layout))

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def element_count(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count if self.shape else 0

    @property
    def nbytes(self) -> int:
        return self.element_count * self.element_bytes

    def is_aligned(self, offset: int = 0) -> bool:
        """True when *offset* (bytes) satisfies this alignment."""
        return int(offset) % self.alignment_bytes == 0

    def compatible_with(self, other: "Alignment") -> bool:
        """Same dtype, shape, layout, axes and element width with compatible alignment."""
        return (
            self.dtype == other.dtype
            and self.layout == other.layout
            and self.axes == other.axes
            and self.shape == other.shape
            and self.element_bytes == other.element_bytes
            and max(self.alignment_bytes, other.alignment_bytes)
            % min(self.alignment_bytes, other.alignment_bytes)
            == 0
        )

    def as_dict(self) -> dict:
        return {
            "axes": list(self.axes),
            "shape": list(self.shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "element_bytes": self.element_bytes,
            "alignment_bytes": self.alignment_bytes,
        }


# --------------------------------------------------------------------------
# entries
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CatalogueEntry:
    """An immutable, content-addressed operator or motif record."""

    entry_id: str
    kind: str
    name: str
    version: int = 1
    alignment: Alignment = field(default_factory=Alignment)
    tags: Tuple[str, ...] = ()
    evidence: Tuple[Tuple[str, Any], ...] = ()
    supersedes: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.entry_id):
            raise ValueError("entry_id must be non-empty")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not isinstance(self.version, int) or isinstance(self.version, bool):
            raise TypeError("version must be an int")
        if self.version < 1:
            raise ValueError("version must be >= 1")
        object.__setattr__(self, "entry_id", str(self.entry_id))
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "tags", tuple(sorted({str(t) for t in self.tags})))
        object.__setattr__(self, "evidence", _freeze(dict(self.evidence_map_input())))

    # -- construction helpers ------------------------------------------
    def evidence_map_input(self) -> Mapping[str, Any]:
        ev = self.evidence
        if isinstance(ev, Mapping):
            return ev
        return {k: v for k, v in ev}

    @classmethod
    def create(
        cls,
        entry_id: str,
        kind: str,
        name: str,
        *,
        version: int = 1,
        alignment: Optional[Alignment] = None,
        tags: Sequence[str] = (),
        evidence: Optional[Mapping[str, Any]] = None,
        supersedes: Optional[str] = None,
    ) -> "CatalogueEntry":
        return cls(
            entry_id=entry_id,
            kind=kind,
            name=name,
            version=version,
            alignment=alignment or Alignment(),
            tags=tuple(tags),
            evidence=_freeze(dict(evidence or {})),
            supersedes=supersedes,
        )

    # -- derived data ---------------------------------------------------
    @property
    def key(self) -> EntryKey:
        return (self.entry_id, self.version)

    @property
    def evidence_map(self) -> dict:
        return {k: _thaw(v) for k, v in self.evidence}

    @property
    def evidence_hash(self) -> str:
        return evidence_hash(self.evidence_map)

    @property
    def content_hash(self) -> str:
        return _digest(
            {
                "schema": SCHEMA_VERSION,
                "entry_id": self.entry_id,
                "kind": self.kind,
                "name": self.name,
                "version": self.version,
                "alignment": self.alignment.as_dict(),
                "tags": list(self.tags),
                "evidence_hash": self.evidence_hash,
                "supersedes": self.supersedes,
            }
        )

    @property
    def signature(self) -> Tuple[str, str, str, Tuple[str, ...]]:
        a = self.alignment
        return (self.kind, a.dtype, a.layout, a.axes)

    def next_version(self, **changes: Any) -> "CatalogueEntry":
        """Return a successor entry (version + 1) linked by ``supersedes``."""
        if "entry_id" in changes or "supersedes" in changes:
            raise ValueError("successors retain their id and derive their predecessor")
        if "evidence" in changes:
            changes["evidence"] = _freeze(dict(changes["evidence"]))
        if "tags" in changes:
            changes["tags"] = tuple(changes["tags"])
        changes.setdefault("version", self.version + 1)
        if changes["version"] <= self.version:
            raise ValueError("successor version must be greater than the current one")
        return replace(self, supersedes=self.content_hash, **changes)

    def as_dict(self) -> dict:
        return {
            "entry_id": self.entry_id,
            "kind": self.kind,
            "name": self.name,
            "version": self.version,
            "alignment": self.alignment.as_dict(),
            "tags": list(self.tags),
            "evidence": self.evidence_map,
            "evidence_hash": self.evidence_hash,
            "content_hash": self.content_hash,
            "supersedes": self.supersedes,
        }


# --------------------------------------------------------------------------
# similarity
# --------------------------------------------------------------------------
_WEIGHTS = {"kind": 0.20, "signature": 0.25, "tags": 0.35, "alignment": 0.20}


def _jaccard(a: Tuple[str, ...], b: Tuple[str, ...]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 1.0


def _shape_score(a: Alignment, b: Alignment) -> float:
    if a.rank != b.rank:
        return 0.0
    if a.rank == 0:
        return 1.0
    hits = 0
    for x, y in zip(a.shape, b.shape):
        if x == y:
            hits += 1
        elif x and y:
            hits += min(x, y) / max(x, y)
    return hits / a.rank


def _score(a: CatalogueEntry, b: CatalogueEntry) -> float:
    kind = 1.0 if a.kind == b.kind else 0.0
    signature = 1.0 if a.signature == b.signature else 0.0
    tags = _jaccard(a.tags, b.tags)
    align = (
        0.5 * (1.0 if a.alignment.compatible_with(b.alignment) else 0.0)
        + 0.5 * _shape_score(a.alignment, b.alignment)
    )
    total = (
        _WEIGHTS["kind"] * kind
        + _WEIGHTS["signature"] * signature
        + _WEIGHTS["tags"] * tags
        + _WEIGHTS["alignment"] * align
    )
    return round(min(1.0, max(0.0, total)), 6)


# --------------------------------------------------------------------------
# index
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CatalogueIndex:
    """Immutable catalogue.  Every mutator returns a *new* index."""

    entries: Tuple[CatalogueEntry, ...] = ()
    revision: int = 0
    parent_revision_id: Optional[str] = None
    _by_key: Any = field(default=None, init=False, repr=False, compare=False)
    _revision_id: Any = field(default=None, init=False, repr=False, compare=False)
    _similarity: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.entries, key=lambda e: e.key))
        by_key = {}
        for entry in ordered:
            if entry.key in by_key:
                raise ValueError(f"duplicate catalogue key {entry.key!r}")
            by_key[entry.key] = entry
        object.__setattr__(self, "entries", ordered)
        object.__setattr__(self, "_by_key", MappingProxyType(by_key))
        object.__setattr__(
            self,
            "_revision_id",
            _digest(
                {
                    "schema": SCHEMA_VERSION,
                    "revision": self.revision,
                    "parent": self.parent_revision_id,
                    "entries": [e.content_hash for e in ordered],
                }
            ),
        )
        object.__setattr__(
            self, "_similarity", lru_cache(maxsize=4096)(self._similarity_uncached)
        )

    # -- identity -------------------------------------------------------
    @property
    def revision_id(self) -> str:
        return self._revision_id

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[CatalogueEntry]:
        return iter(self.entries)

    def __contains__(self, key: object) -> bool:
        return key in self._by_key

    # -- lookup ---------------------------------------------------------
    def get(self, entry_id: str, version: Optional[int] = None) -> Optional[CatalogueEntry]:
        if version is not None:
            return self._by_key.get((entry_id, version))
        return self.latest(entry_id)

    def latest(self, entry_id: str) -> Optional[CatalogueEntry]:
        """Highest-version entry for *entry_id*, or ``None``."""
        found = [e for e in self.entries if e.entry_id == entry_id]
        return max(found, key=lambda e: e.version) if found else None

    def versions(self, entry_id: str) -> Tuple[CatalogueEntry, ...]:
        return tuple(e for e in self.entries if e.entry_id == entry_id)

    def latest_entries(self) -> Tuple[CatalogueEntry, ...]:
        seen = {}
        for entry in self.entries:
            cur = seen.get(entry.entry_id)
            if cur is None or entry.version > cur.version:
                seen[entry.entry_id] = entry
        return tuple(seen[k] for k in sorted(seen))

    # -- exact typed filters --------------------------------------------
    _FIELDS = {
        "entry_id": lambda e: e.entry_id,
        "kind": lambda e: e.kind,
        "name": lambda e: e.name,
        "version": lambda e: e.version,
        "supersedes": lambda e: e.supersedes,
        "evidence_hash": lambda e: e.evidence_hash,
        "content_hash": lambda e: e.content_hash,
        "dtype": lambda e: e.alignment.dtype,
        "layout": lambda e: e.alignment.layout,
        "axes": lambda e: e.alignment.axes,
        "shape": lambda e: e.alignment.shape,
        "rank": lambda e: e.alignment.rank,
        "element_bytes": lambda e: e.alignment.element_bytes,
        "alignment_bytes": lambda e: e.alignment.alignment_bytes,
        "tags": lambda e: e.tags,
    }

    @staticmethod
    def _exact(actual: Any, expected: Any) -> bool:
        """Type-exact equality: same concrete type *and* equal value."""
        if isinstance(expected, (list, tuple)) and isinstance(actual, tuple):
            expected = tuple(expected)
        if type(actual) is not type(expected):
            return False
        if isinstance(actual, tuple):
            return len(actual) == len(expected) and all(CatalogueIndex._exact(a, b) for a, b in zip(actual, expected))
        return actual == expected

    def filter(self, **criteria: Any) -> "CatalogueIndex":
        """Return a new index holding entries matching *all* criteria exactly.

        Unknown criteria names raise ``KeyError``; values must match both the
        type and the value of the stored field.
        """
        getters = []
        for name, expected in criteria.items():
            try:
                getters.append((self._FIELDS[name], expected))
            except KeyError:
                raise KeyError(f"unknown filter field {name!r}") from None
        kept = tuple(
            e
            for e in self.entries
            if all(self._exact(get(e), exp) for get, exp in getters)
        )
        return self._derive(kept, bump=False)

    def with_tags(self, *tags: str, require_all: bool = True) -> "CatalogueIndex":
        """Filter by tag membership (exact string tags)."""
        want = {str(t) for t in tags}
        test = (lambda s: want <= s) if require_all else (lambda s: bool(want & s))
        return self._derive(
            tuple(e for e in self.entries if test(set(e.tags))), bump=False
        )

    # -- immutable mutation ---------------------------------------------
    def _derive(self, entries: Tuple[CatalogueEntry, ...], bump: bool) -> "CatalogueIndex":
        return CatalogueIndex(
            entries=entries,
            revision=self.revision + 1 if bump else self.revision,
            parent_revision_id=self.revision_id if bump else self.parent_revision_id,
        )

    def add(self, entry: CatalogueEntry) -> "CatalogueIndex":
        """Add *entry*; raises on a conflicting duplicate ``(id, version)``."""
        existing = self._by_key.get(entry.key)
        if existing is not None:
            if existing.content_hash == entry.content_hash:
                return self
            raise ValueError(f"conflicting entry for key {entry.key!r}")
        return self._derive(self.entries + (entry,), bump=True)

    def extend(self, entries: Sequence[CatalogueEntry]) -> "CatalogueIndex":
        index = self
        for entry in entries:
            index = index.add(entry)
        return index

    def supersede(self, entry_id: str, **changes: Any) -> "CatalogueIndex":
        """Append a new version of *entry_id* built from its latest version."""
        current = self.latest(entry_id)
        if current is None:
            raise KeyError(f"unknown entry_id {entry_id!r}")
        return self.add(current.next_version(**changes))

    def remove(self, entry_id: str, version: Optional[int] = None) -> "CatalogueIndex":
        kept = tuple(
            e
            for e in self.entries
            if not (e.entry_id == entry_id and (version is None or e.version == version))
        )
        if len(kept) == len(self.entries):
            raise KeyError(f"unknown entry {(entry_id, version)!r}")
        return self._derive(kept, bump=True)

    # -- similarity ------------------------------------------------------
    def _similarity_uncached(self, left: EntryKey, right: EntryKey) -> float:
        try:
            a, b = self._by_key[left], self._by_key[right]
        except KeyError as exc:
            raise KeyError(f"unknown catalogue key {exc.args[0]!r}") from None
        return _score(a, b)

    def similarity(self, left: EntryKey, right: EntryKey) -> float:
        """Cached similarity in ``[0, 1]`` between two ``(entry_id, version)``."""
        if left > right:
            left, right = right, left
        return self._similarity(left, right)

    def nearest(
        self, key: EntryKey, limit: int = 5, min_score: float = 0.0
    ) -> Tuple[Tuple[CatalogueEntry, float], ...]:
        """Best-scoring other entries, sorted by score then key."""
        if key not in self._by_key:
            raise KeyError(f"unknown catalogue key {key!r}")
        scored = [
            (entry, self.similarity(key, entry.key))
            for entry in self.entries
            if entry.key != key
        ]
        scored = [pair for pair in scored if pair[1] >= min_score]
        scored.sort(key=lambda pair: (-pair[1], pair[0].key))
        return tuple(scored[: max(0, int(limit))])

    def similarity_cache_info(self):
        """``functools`` cache statistics for this index's similarity cache."""
        return self._similarity.cache_info()

    # -- export ----------------------------------------------------------
    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "revision": self.revision,
            "revision_id": self.revision_id,
            "parent_revision_id": self.parent_revision_id,
            "entries": [e.as_dict() for e in self.entries],
        }


EMPTY_INDEX = CatalogueIndex()
