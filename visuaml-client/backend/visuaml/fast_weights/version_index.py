"""VisuaML fast-weight snapshot versions.

Externally visible, typed snapshot versions with half-open validity windows.

Scope note (deliberate, not marketing): everything in this module is
bookkeeping *around* frozen artifacts.  Committing a revision never mutates any
model's weights and never teaches a model anything.  External versioning is not
continual learning, not online adaptation and not memory -- it only records
which immutable snapshot was authoritative for a scope over an interval of
logical ticks, in a way that can be audited and replayed.

Guarantees implemented and checkable here:

* monotonic updates      -- revisions are 1..n per scope, ticks strictly rise
* scoped boundary identity -- identity is ``(scope, revision)``; scopes never
  share a revision sequence, so a bare revision number is never authoritative
* rollback to an explicit revision -- rollback copies an older payload forward
  as a *new* revision; history is append-only, nothing is rewritten
* tombstones             -- a scope can be retired (and later resurrected)
* digest chain           -- every entry hashes its body plus its predecessor's
  digest, over the whole store in append order
* independent JSON replay -- :meth:`SnapshotStore.replay` rebuilds a store from
  JSON, recomputing every digest from scratch and rejecting any mismatch
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = [
    "GENESIS_DIGEST",
    "SnapshotError",
    "MonotonicityError",
    "ChainError",
    "UnknownRevision",
    "VersionKey",
    "SnapshotVersion",
    "SnapshotStore",
]

GENESIS_DIGEST = "0" * 64

JSONDict = Dict[str, Any]
_RECORD_KEYS = {
    "scope", "revision", "valid_from", "valid_to", "payload", "parent_digest",
    "digest", "tombstone", "source_revision", "note",
}
_DIGEST = re.compile(r"[0-9a-f]{64}")


class SnapshotError(RuntimeError):
    """Base class for snapshot versioning failures."""


class MonotonicityError(SnapshotError):
    """Raised when revisions or validity windows would move backwards."""


class ChainError(SnapshotError):
    """Raised when a digest or a parent link does not verify."""


class UnknownRevision(SnapshotError):
    """Raised when an explicit revision or scope does not exist."""


def _digest_of(body: JSONDict, parent_digest: str) -> str:
    blob = json.dumps(
        {"parent": parent_digest, "body": body},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _freeze_payload(payload: Optional[JSONDict]) -> Optional[JSONDict]:
    """Detach and validate a payload: JSON-serialisable mapping, or None."""
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict or None")
    decoded = json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
    if decoded != payload:
        raise ValueError("payload must use canonical JSON types and string keys")
    return decoded


def _scope(scope):
    if type(scope) is not str or not scope:
        raise ValueError("scope must be a non-empty string")


def _read_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ChainError("duplicate snapshot JSON key")
    return result


def _reject_constant(value):
    raise ChainError(f"unsupported JSON value: {value}")


@dataclass(frozen=True, order=True)
class VersionKey:
    """Scoped boundary identity of a snapshot: ``scope@revision``."""

    scope: str
    revision: int

    def __str__(self) -> str:  # pragma: no cover - trivial
        return "{}@{}".format(self.scope, self.revision)


@dataclass(frozen=True)
class SnapshotVersion:
    """One immutable, externally visible snapshot revision.

    ``valid_to`` is the only field that is ever rewritten (when the window is
    closed by a successor) and it is therefore excluded from the digest body,
    so closing a window can never invalidate the chain.
    """

    scope: str
    revision: int
    valid_from: int
    valid_to: Optional[int] = None
    payload: Optional[JSONDict] = None
    parent_digest: str = GENESIS_DIGEST
    digest: str = ""
    tombstone: bool = False
    source_revision: Optional[int] = None
    note: Optional[str] = None

    # -- identity ---------------------------------------------------------
    @property
    def key(self) -> VersionKey:
        return VersionKey(self.scope, self.revision)

    # -- validity window --------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self.valid_to is None

    @property
    def is_live(self) -> bool:
        """Open window and not a tombstone."""
        return self.valid_to is None and not self.tombstone

    def contains(self, tick: int) -> bool:
        """Half-open containment: ``valid_from <= tick < valid_to``."""
        if tick < self.valid_from:
            return False
        return self.valid_to is None or tick < self.valid_to

    # -- digest -----------------------------------------------------------
    def body(self) -> JSONDict:
        return {
            "scope": self.scope,
            "revision": self.revision,
            "valid_from": self.valid_from,
            "payload": self.payload,
            "tombstone": self.tombstone,
            "source_revision": self.source_revision,
            "note": self.note,
        }

    def compute_digest(self) -> str:
        return _digest_of(self.body(), self.parent_digest)

    # -- serialisation ----------------------------------------------------
    def to_record(self) -> JSONDict:
        record = self.body()
        record["valid_to"] = self.valid_to
        record["parent_digest"] = self.parent_digest
        record["digest"] = self.digest
        return record

    @classmethod
    def from_record(cls, record: JSONDict) -> "SnapshotVersion":
        if type(record) is not dict or set(record) != _RECORD_KEYS:
            raise ChainError("unexpected snapshot record fields")
        try:
            _scope(record["scope"])
            for name in ("revision", "valid_from", "valid_to", "source_revision"):
                value = record[name]
                if value is None and name in ("valid_to", "source_revision"):
                    continue
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            if record["valid_to"] is not None and record["valid_to"] <= record["valid_from"]:
                raise ValueError("window closes at or before its start")
            for name in ("digest", "parent_digest"):
                if type(record[name]) is not str or _DIGEST.fullmatch(record[name]) is None:
                    raise ValueError(f"invalid {name}")
            if type(record["tombstone"]) is not bool:
                raise ValueError("tombstone must be a boolean")
            if record["tombstone"] != (record["payload"] is None):
                raise ValueError("only tombstones have no payload")
            if record["note"] is not None and type(record["note"]) is not str:
                raise ValueError("note must be a string or None")
            return cls(**(record | {"payload": _freeze_payload(record["payload"])}))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ChainError("invalid snapshot record") from exc


def _detached(version: SnapshotVersion) -> SnapshotVersion:
    return replace(version, payload=_freeze_payload(version.payload))


class SnapshotStore:
    """Append-only, digest-chained store of scoped snapshot versions.

    The store holds metadata only.  Nothing here trains, fine-tunes or
    otherwise updates a model; it records which frozen snapshot a scope pointed
    at, and when. Callers synchronize concurrent edits. The digest chain
    checks internal consistency and must be anchored externally for authenticity.
    """

    def __init__(self, clock: Optional[Callable[[], int]] = None) -> None:
        self._clock = clock
        self._tick = 0
        self._history: Dict[str, List[SnapshotVersion]] = {}
        self._log: List[Tuple[str, int]] = []
        self._head_digest = GENESIS_DIGEST

    # -- clock ------------------------------------------------------------
    def _next_tick(self) -> int:
        if self._clock is None:
            self._tick += 1
            return self._tick
        tick = self._clock()
        if type(tick) is not int:
            raise MonotonicityError("clock must return integer ticks")
        if tick <= self._tick:
            raise MonotonicityError(
                "clock went backwards: {} after {}".format(tick, self._tick)
            )
        self._tick = tick
        return tick

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def head_digest(self) -> str:
        return self._head_digest

    # -- writes -----------------------------------------------------------
    def _append(
        self,
        scope: str,
        payload: Optional[JSONDict],
        tombstone: bool,
        source_revision: Optional[int],
        note: Optional[str],
    ) -> SnapshotVersion:
        _scope(scope)
        if note is not None and type(note) is not str:
            raise ValueError("note must be a string or None")
        entries = self._history.get(scope, [])
        revision = entries[-1].revision + 1 if entries else 1
        tick = self._next_tick()
        if entries and tick <= entries[-1].valid_from:
            raise MonotonicityError("validity windows must strictly advance")

        version = SnapshotVersion(
            scope=scope,
            revision=revision,
            valid_from=tick,
            valid_to=None,
            payload=payload,
            parent_digest=self._head_digest,
            tombstone=tombstone,
            source_revision=source_revision,
            note=note,
        )
        version = replace(version, digest=version.compute_digest())

        if entries:  # close the predecessor's window at this tick
            entries[-1] = replace(entries[-1], valid_to=tick)
        entries.append(version)
        self._history[scope] = entries
        self._log.append((scope, revision))
        self._head_digest = version.digest
        return _detached(version)

    def commit(
        self, scope: str, payload: JSONDict, note: Optional[str] = None
    ) -> SnapshotVersion:
        """Publish a new revision of ``scope``; returns the new version."""
        if payload is None:
            raise ValueError("commit requires a payload; use tombstone() to retire")
        return self._append(scope, _freeze_payload(payload), False, None, note)

    def tombstone(self, scope: str, note: Optional[str] = None) -> SnapshotVersion:
        """Retire ``scope``.  The scope has no current version afterwards."""
        current = self.current(scope)
        if current is None:
            raise UnknownRevision("scope {!r} has no live version".format(scope))
        return self._append(scope, None, True, None, note)

    def rollback(
        self, scope: str, revision: int, note: Optional[str] = None
    ) -> SnapshotVersion:
        """Re-publish the payload of an explicit earlier ``revision``.

        History is never rewritten: the old payload moves forward as a brand
        new revision whose ``source_revision`` records the origin.
        """
        target = self.revision(scope, revision)
        if target.tombstone:
            raise UnknownRevision(
                "cannot roll back to tombstone {}".format(target.key)
            )
        return self._append(scope, target.payload, False, target.revision, note)

    # -- reads ------------------------------------------------------------
    def scopes(self) -> List[str]:
        return sorted(self._history)

    def history(self, scope: str) -> List[SnapshotVersion]:
        if scope not in self._history:
            raise UnknownRevision("unknown scope {!r}".format(scope))
        return [_detached(version) for version in self._history[scope]]

    def revision(self, scope: str, revision: int) -> SnapshotVersion:
        """Explicit scoped lookup; a bare revision number is never enough."""
        entries = self._history.get(scope)
        if not entries:
            raise UnknownRevision("unknown scope {!r}".format(scope))
        if type(revision) is not int or not 1 <= revision <= len(entries):
            raise UnknownRevision(
                "unknown revision {}@{}".format(scope, revision)
            )
        return _detached(entries[revision - 1])

    def get(self, key: VersionKey) -> SnapshotVersion:
        return self.revision(key.scope, key.revision)

    def current(self, scope: str) -> Optional[SnapshotVersion]:
        """Live version of ``scope``, or None if absent or tombstoned."""
        entries = self._history.get(scope)
        if not entries:
            return None
        last = entries[-1]
        return _detached(last) if last.is_live else None

    def boundary(self, scope: str) -> Optional[VersionKey]:
        """Scoped identity currently exposed at the boundary."""
        current = self.current(scope)
        return None if current is None else current.key

    def at(self, scope: str, tick: int) -> Optional[SnapshotVersion]:
        """Version whose validity window contains ``tick`` (tombstones too)."""
        if type(tick) is not int or tick < 0:
            raise ValueError("tick must be a non-negative integer")
        for version in self._history.get(scope, ()):
            if version.contains(tick):
                return _detached(version)
        return None

    def entries(self) -> List[SnapshotVersion]:
        """All versions in append (digest chain) order."""
        return [_detached(self._history[scope][rev - 1]) for scope, rev in self._log]

    def __iter__(self) -> Iterator[SnapshotVersion]:
        return iter(self.entries())

    def __len__(self) -> int:
        return len(self._log)

    # -- verification -----------------------------------------------------
    def verify_monotonic(self) -> bool:
        for scope, entries in self._history.items():
            previous: Optional[SnapshotVersion] = None
            for index, version in enumerate(entries):
                if version.scope != scope:
                    raise MonotonicityError("scope mismatch in {!r}".format(scope))
                if version.revision != index + 1:
                    raise MonotonicityError(
                        "non-contiguous revision {}".format(version.key)
                    )
                if previous is not None:
                    if version.valid_from <= previous.valid_from:
                        raise MonotonicityError(
                            "validity window not advancing at {}".format(version.key)
                        )
                    if previous.valid_to != version.valid_from:
                        raise MonotonicityError(
                            "validity gap or overlap before {}".format(version.key)
                        )
                previous = version
            if entries and entries[-1].valid_to is not None:
                raise MonotonicityError(
                    "last window of {!r} must stay open".format(scope)
                )
        if len(set(self._log)) != len(self._log):
            raise MonotonicityError("duplicate scoped identity in log")
        return True

    def verify_chain(self) -> bool:
        parent = GENESIS_DIGEST
        for version in self.entries():
            if version.parent_digest != parent:
                raise ChainError("broken parent link at {}".format(version.key))
            recomputed = version.compute_digest()
            if recomputed != version.digest:
                raise ChainError("digest mismatch at {}".format(version.key))
            parent = version.digest
        if parent != self._head_digest:
            raise ChainError("head digest does not match chain")
        return True

    def verify(self) -> bool:
        """Verify monotonicity and the digest chain; raise on any failure."""
        return self.verify_monotonic() and self.verify_chain()

    # -- serialisation ----------------------------------------------------
    def records(self) -> List[JSONDict]:
        return [version.to_record() for version in self.entries()]

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(
            {"head_digest": self._head_digest, "entries": self.records()},
            indent=indent,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )

    @classmethod
    def replay(cls, text: str) -> "SnapshotStore":
        """Rebuild a store from JSON, verifying every digest independently.

        Digests are recomputed from the record bodies rather than trusted, and
        the replayed store is re-verified end to end before being returned.
        """
        try:
            document = json.loads(text, object_pairs_hook=_read_object, parse_constant=_reject_constant)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ChainError("malformed snapshot JSON") from exc
        if type(document) is not dict or set(document) != {"entries", "head_digest"} or (
            type(document["entries"]) is not list
        ):
            raise ChainError("malformed snapshot document")

        store = cls()
        parent = GENESIS_DIGEST
        for record in document["entries"]:
            version = SnapshotVersion.from_record(record)
            if version.parent_digest != parent:
                raise ChainError("broken parent link at {}".format(version.key))
            if version.compute_digest() != version.digest:
                raise ChainError("digest mismatch at {}".format(version.key))
            entries = store._history.setdefault(version.scope, [])
            if version.revision != len(entries) + 1:
                raise MonotonicityError(
                    "non-contiguous revision {}".format(version.key)
                )
            if version.valid_from <= store._tick:
                raise MonotonicityError("replayed ticks must strictly advance across the store")
            if entries and entries[-1].valid_to != version.valid_from:
                raise MonotonicityError("supplied validity window disagrees with its successor")
            if version.tombstone and (not entries or entries[-1].tombstone):
                raise ChainError("cannot tombstone a scope that is not live")
            source_revision = version.source_revision
            if source_revision is not None:
                if version.tombstone or source_revision > len(entries):
                    raise ChainError("rollback origin must be an earlier revision in the same scope")
                earlier = entries[source_revision-1]
                if earlier.tombstone or earlier.payload != version.payload:
                    raise ChainError("rollback payload disagrees with its explicit origin")
            entries.append(version)
            store._log.append((version.scope, version.revision))
            store._tick = version.valid_from
            parent = version.digest

        store._head_digest = parent
        if document["head_digest"] != parent:
            raise ChainError("head digest does not match replayed chain")
        store.verify()
        return store
