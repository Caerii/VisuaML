"""VisuaML fast-weight qwen archive.

Reader for archived *effective-query tapes* captured from a local Qwen run.

Scope / guarantees
------------------
* Pure NumPy + stdlib. No ``torch`` import, no model load, no network.
* ``numpy.load(..., allow_pickle=False)`` only, so a hostile ``.npz`` cannot
  execute code while being opened.
* Everything stored in the archive (names, strings, comments) is treated as
  **data**: it is validated, never evaluated.

Expected archive layout (all keys required unless marked optional)
------------------------------------------------------------------
``query``       float16/float32/float64, shape ``(n_tokens, n_heads, head_dim)``
``tokens``      int16/int32/int64, shape ``(n_tokens,)``
``positions``   int32/int64, shape ``(n_tokens,)``, a contiguous run p0..p0+n-1
``decay``       optional float, shape ``(n_tokens,)``, required when the
                recurrence convention is ``"linear"``; values in (0, 1]
``meta``        1-element array of a fixed-length unicode dtype holding a JSON
                object with at least ``{"checkpoint": str,
                "recurrence": "causal"|"linear"|"bidirectional"}``

Public API
----------
``load_tape``        validate an ``.npz`` and return an in-memory tape
``to_portable``      tape -> JSON-safe dict (lists + plain scalars)
``from_portable``    JSON-safe dict -> tape (arrays restored)
``roundtrip_check``  assert ``from_portable(to_portable(t))`` equals ``t``
``quality_report``   finite/degenerate/saturation statistics for a tape

Round-trip example (illustrative; not executed here)::

    tape = load_tape("tapes/qwen3-4b-layer07.npz", checkpoint="qwen3-4b")
    doc = to_portable(tape)                 # json.dumps(doc) is safe
    assert roundtrip_check(tape, from_portable(doc))
    print(quality_report(tape)["query_rms"])
"""

from __future__ import annotations

from contextlib import contextmanager

import json
import math
import os
import re
from zipfile import BadZipFile, ZipFile

import numpy as np

__all__ = [
    "TapeError",
    "MAX_ARCHIVE_BYTES",
    "MAX_TOKENS",
    "RECURRENCES",
    "load_tape",
    "load_audit_effective_queries",
    "to_portable",
    "from_portable",
    "roundtrip_check",
    "quality_report",
]

# --------------------------------------------------------------------------
# limits -- deliberately conservative; override per call where it is justified
# --------------------------------------------------------------------------

MAX_ARCHIVE_BYTES = 512 * 1024 * 1024  # on-disk size of the .npz
MAX_DECODED_BYTES = 2 * 1024 * 1024 * 1024  # sum of decompressed arrays
MAX_TOKENS = 1 << 20
MAX_HEADS = 256
MAX_HEAD_DIM = 1024
MAX_META_CHARS = 64 * 1024

RECURRENCES = ("causal", "linear", "bidirectional")

_QUERY_DTYPES = (np.float16, np.float32, np.float64)
_TOKEN_DTYPES = (np.int16, np.int32, np.int64)
_POS_DTYPES = (np.int32, np.int64)
_DECAY_DTYPES = (np.float16, np.float32, np.float64)

_REQUIRED_KEYS = ("query", "tokens", "positions", "meta")
_OPTIONAL_KEYS = ("decay",)


class TapeError(ValueError):
    """Raised when an archive does not satisfy the documented contract."""


# --------------------------------------------------------------------------
# small validation helpers
# --------------------------------------------------------------------------


def _check_dtype(arr, name, allowed):
    if arr.dtype.hasobject or arr.dtype.kind in "OSV":
        raise TapeError(f"{name!r}: object/opaque dtype {arr.dtype!r} is rejected")
    if not any(arr.dtype == np.dtype(d) for d in allowed):
        names = ", ".join(np.dtype(d).name for d in allowed)
        raise TapeError(f"{name!r}: dtype {arr.dtype.name} not in ({names})")


def _check_shape(arr, name, ndim):
    if arr.ndim != ndim:
        raise TapeError(f"{name!r}: expected {ndim} axes, got {arr.ndim} {arr.shape}")


def _as_contiguous(arr):
    """Return a C-contiguous, writable, non-aliasing copy if needed."""
    if arr.flags["C_CONTIGUOUS"] and arr.flags["OWNDATA"] and arr.flags["WRITEABLE"]:
        return arr
    return np.ascontiguousarray(arr).copy()


def _parse_meta(raw, *, max_chars=MAX_META_CHARS):
    """Decode the ``meta`` array into a plain dict without pickle."""
    arr = np.asarray(raw)
    if arr.dtype.hasobject:
        raise TapeError("'meta': object dtype is rejected (pickle is disabled)")
    if arr.dtype.kind not in "US":
        raise TapeError(f"'meta': expected text dtype, got {arr.dtype.name}")
    if arr.size != 1:
        raise TapeError(f"'meta': expected exactly 1 element, got {arr.size}")
    text = arr.reshape(-1)[0]
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TapeError(f"'meta': not valid UTF-8 ({exc})") from exc
    if len(text) > max_chars:
        raise TapeError(f"'meta': {len(text)} chars exceeds limit {max_chars}")
    try:
        meta = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TapeError(f"'meta': not valid JSON ({exc})") from exc
    if not isinstance(meta, dict):
        raise TapeError(f"'meta': expected a JSON object, got {type(meta).__name__}")
    return meta


def _check_positions(positions, n_tokens):
    """Positions must be an unbroken, strictly ascending run of length n."""
    if positions.shape[0] != n_tokens:
        raise TapeError(
            f"'positions': length {positions.shape[0]} != n_tokens {n_tokens}"
        )
    if n_tokens == 0:
        return 0
    start = int(positions[0])
    if start < 0:
        raise TapeError(f"'positions': negative start offset {start}")
    if start + n_tokens - 1 > np.iinfo(positions.dtype).max:
        raise TapeError("positions overflow their declared dtype")
    expected = np.arange(n_tokens, dtype=positions.dtype) + start
    if not np.array_equal(positions, expected):
        bad = int(np.flatnonzero(positions != expected)[0])
        raise TapeError(
            "'positions': tokens are not contiguous; first gap/disorder at index "
            f"{bad} (got {int(positions[bad])}, expected {int(expected[bad])})"
        )
    return start


def _check_recurrence(meta, tape):
    """Enforce the per-convention invariants."""
    conv = meta.get("recurrence")
    if conv not in RECURRENCES:
        raise TapeError(f"'meta.recurrence': {conv!r} not in {RECURRENCES}")
    decay = tape.get("decay")
    if conv == "linear":
        if decay is None:
            raise TapeError("recurrence 'linear' requires a 'decay' array")
        if decay.shape[0] != tape["tokens"].shape[0]:
            raise TapeError("'decay': length does not match the token axis")
        d = decay.astype(np.float64, copy=False)
        if not np.all(np.isfinite(d)):
            raise TapeError("'decay': contains non-finite values")
        if np.any(d <= 0.0) or np.any(d > 1.0):
            raise TapeError("'decay': values must lie in (0, 1]")
    elif decay is not None:
        raise TapeError(f"recurrence {conv!r} must not carry a 'decay' array")

    if conv == "causal" and tape["start_position"] != 0:
        # A causal tape is a prefix of the sequence; a non-zero offset means a
        # fragment was archived and the recurrence state is not reconstructible.
        raise TapeError(
            "recurrence 'causal' requires positions to start at 0 "
            f"(got {tape['start_position']})"
        )
    return conv


def _check_checkpoint(meta, expected):
    ckpt = meta.get("checkpoint")
    if not isinstance(ckpt, str) or not ckpt.strip():
        raise TapeError("'meta.checkpoint': missing or not a non-empty string")
    if len(ckpt) > 256:
        raise TapeError("'meta.checkpoint': implausibly long identifier")
    if expected is not None and ckpt != expected:
        raise TapeError(
            f"checkpoint mismatch: archive has {ckpt!r}, caller expected {expected!r}"
        )
    return ckpt


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


@contextmanager
def _open_npz(path, archive_limit, decoded_limit):
    if archive_limit <= 0 or decoded_limit <= 0:
        raise ValueError("archive and decoded byte limits must be positive")
    with open(path, "rb") as raw:
        if os.fstat(raw.fileno()).st_size > archive_limit:
            raise TapeError("compressed archive exceeds the supplied byte limit")
        try:
            with ZipFile(raw) as z:
                entries = z.infolist()
                names = {entry.filename for entry in entries}
                if len(entries) != len(names) or any(
                    not re.fullmatch(r"[A-Za-z0-9_.-]+[.]npy", name) for name in names
                ):
                    raise TapeError(
                        "archive contains duplicate or unexpected member names"
                    )
                if sum(entry.file_size for entry in entries) > decoded_limit:
                    raise TapeError(
                        "declared decoded archive exceeds the supplied byte limit"
                    )
                for entry in entries:
                    with z.open(entry) as member:
                        version = np.lib.format.read_magic(member)
                        if version not in ((1, 0), (2, 0), (3, 0)):
                            raise TapeError("unsupported NumPy header version")
                        if version == (3, 0):
                            raise TapeError(
                                "Unicode structured array headers are unsupported"
                            )
                        read = (
                            np.lib.format.read_array_header_1_0
                            if version == (1, 0)
                            else np.lib.format.read_array_header_2_0
                        )
                        shape, _, dtype = read(member)
                        if (
                            dtype.hasobject
                            or dtype.fields
                            or math.prod(shape) * dtype.itemsize
                            != entry.file_size - member.tell()
                        ):
                            raise TapeError(
                                "invalid NumPy member shape, dtype or payload length"
                            )
            raw.seek(0)
            with np.load(raw, allow_pickle=False) as data:
                yield data
        except TapeError:
            raise
        except (BadZipFile, OSError, ValueError, OverflowError) as exc:
            raise TapeError("invalid numerical tape archive") from exc


def load_tape(
    path,
    *,
    checkpoint=None,
    max_archive_bytes=MAX_ARCHIVE_BYTES,
    max_decoded_bytes=MAX_DECODED_BYTES,
    max_tokens=MAX_TOKENS,
    require_finite=True,
):
    """Load and fully validate one effective-query tape from ``path``.

    Returns a dict with keys ``query``, ``tokens``, ``positions``,
    ``start_position``, ``decay`` (or ``None``), ``recurrence``,
    ``checkpoint`` and ``meta``.

    Raises ``TapeError`` on any contract violation; never unpickles.
    """
    with _open_npz(path, max_archive_bytes, max_decoded_bytes) as archive:
        names = set(archive.files)
        missing = sorted(set(_REQUIRED_KEYS) - names)
        unknown = sorted(names - set(_REQUIRED_KEYS) - set(_OPTIONAL_KEYS))
        if missing or unknown:
            raise TapeError(f"missing arrays={missing}, unexpected arrays={unknown}")
        raw = {key: archive[key] for key in sorted(names)}

    meta = _parse_meta(raw["meta"])

    query = raw["query"]
    tokens = raw["tokens"]
    positions = raw["positions"]

    _check_dtype(query, "query", _QUERY_DTYPES)
    _check_dtype(tokens, "tokens", _TOKEN_DTYPES)
    _check_dtype(positions, "positions", _POS_DTYPES)
    _check_shape(query, "query", 3)
    _check_shape(tokens, "tokens", 1)
    _check_shape(positions, "positions", 1)

    n_tokens, n_heads, head_dim = (int(x) for x in query.shape)
    if n_tokens > max_tokens:
        raise TapeError(f"n_tokens {n_tokens} exceeds limit {max_tokens}")
    if not 1 <= n_heads <= MAX_HEADS:
        raise TapeError(f"n_heads {n_heads} outside 1..{MAX_HEADS}")
    if not 1 <= head_dim <= MAX_HEAD_DIM:
        raise TapeError(f"head_dim {head_dim} outside 1..{MAX_HEAD_DIM}")
    if tokens.shape[0] != n_tokens:
        raise TapeError(
            f"axis mismatch: query has {n_tokens} rows, tokens has {tokens.shape[0]}"
        )
    if np.any(tokens < 0):
        raise TapeError("'tokens': negative token ids")

    start = _check_positions(positions, n_tokens)

    if require_finite and not np.all(np.isfinite(query)):
        raise TapeError("'query': contains NaN or Inf")

    decay = raw.get("decay")
    if decay is not None:
        _check_dtype(decay, "decay", _DECAY_DTYPES)
        _check_shape(decay, "decay", 1)
        decay = _as_contiguous(decay)

    tape = {
        "query": _as_contiguous(query),
        "tokens": _as_contiguous(tokens),
        "positions": _as_contiguous(positions),
        "start_position": start,
        "decay": decay,
        "meta": meta,
    }
    tape["recurrence"] = _check_recurrence(meta, tape)
    tape["checkpoint"] = _check_checkpoint(meta, checkpoint)
    return tape


# --------------------------------------------------------------------------
# portable dict conversion
# --------------------------------------------------------------------------

_SCHEMA = "visuaml.qwen.eqtape/1"


def to_portable(tape):
    """Convert a tape into a JSON-serialisable dict (lists + plain scalars).

    Float values are emitted as Python floats. Widening float16/float32 to
    Python float and narrowing back is exact, so the conversion is lossless
    for every dtype this module accepts.
    """
    query = np.asarray(tape["query"])
    tokens = np.asarray(tape["tokens"])
    positions = np.asarray(tape["positions"])
    decay = tape.get("decay")

    doc = {
        "schema": _SCHEMA,
        "checkpoint": tape["checkpoint"],
        "recurrence": tape["recurrence"],
        "start_position": int(tape["start_position"]),
        "shape": [int(x) for x in query.shape],
        "dtypes": {
            "query": query.dtype.name,
            "tokens": tokens.dtype.name,
            "positions": positions.dtype.name,
        },
        "query": query.tolist(),
        "tokens": [int(t) for t in tokens.tolist()],
        "meta": json.loads(json.dumps(tape.get("meta", {}))),
    }
    if decay is not None:
        decay = np.asarray(decay)
        doc["dtypes"]["decay"] = decay.dtype.name
        doc["decay"] = [float(v) for v in decay.tolist()]
    return doc


def from_portable(doc):
    """Rebuild a tape from :func:`to_portable` output, re-validating it."""
    if not isinstance(doc, dict):
        raise TapeError(f"portable document must be a dict, got {type(doc).__name__}")
    if doc.get("schema") != _SCHEMA:
        raise TapeError(f"unknown schema {doc.get('schema')!r}, expected {_SCHEMA!r}")

    dtypes = doc.get("dtypes")
    if not isinstance(dtypes, dict):
        raise TapeError("portable document is missing a 'dtypes' mapping")

    def _restore(key, allowed):
        name = dtypes.get(key)
        if not any(name == np.dtype(d).name for d in allowed):
            raise TapeError(f"{key!r}: dtype {name!r} is not permitted")
        dtype = np.dtype(name)
        raw = np.asarray(doc[key])
        if dtype.kind == "i" and (
            raw.dtype.kind not in "iu"
            or np.any(raw < 0)
            or np.any(raw > np.iinfo(dtype).max)
        ):
            raise TapeError(f"{key!r}: invalid or out-of-range integer data")
        try:
            result = np.ascontiguousarray(raw, dtype=dtype)
        except (ValueError, OverflowError, TypeError) as exc:
            raise TapeError(f"{key!r}: invalid portable numeric value") from exc
        if not np.isfinite(result).all():
            raise TapeError(f"{key!r}: portable values must be finite")
        return result

    query = _restore("query", _QUERY_DTYPES)
    tokens = _restore("tokens", _TOKEN_DTYPES)
    _check_shape(query, "query", 3)
    _check_shape(tokens, "tokens", 1)
    positions_shape = tokens.shape[0]
    start = doc.get("start_position", 0)
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        raise TapeError("invalid portable start position")
    pos_dtype = np.dtype(dtypes.get("positions", "int64"))
    if not any(pos_dtype == np.dtype(d) for d in _POS_DTYPES):
        raise TapeError(f"'positions': dtype {pos_dtype.name} is not permitted")
    if (
        positions_shape > MAX_TOKENS
        or start + max(positions_shape - 1, 0) > np.iinfo(pos_dtype).max
    ):
        raise TapeError("portable position count or coordinate exceeds its bounds")
    positions = np.arange(positions_shape, dtype=pos_dtype) + start

    _check_shape(query, "query", 3)
    if list(query.shape) != [int(x) for x in doc.get("shape", query.shape)]:
        raise TapeError("'query': data does not match the declared shape")
    if query.shape[0] != tokens.shape[0]:
        raise TapeError("axis mismatch between 'query' and 'tokens'")
    _check_positions(positions, tokens.shape[0])

    decay = None
    if "decay" in doc:
        d_dtype = np.dtype(dtypes.get("decay", "float32"))
        if not any(d_dtype == np.dtype(x) for x in _DECAY_DTYPES):
            raise TapeError(f"'decay': dtype {d_dtype.name} is not permitted")
        decay = _restore("decay", _DECAY_DTYPES)
        _check_shape(decay, "decay", 1)

    meta = doc.get("meta") or {}
    if not isinstance(meta, dict):
        raise TapeError("'meta': expected an object")
    meta = dict(meta)
    for key in ("checkpoint", "recurrence"):
        if key in meta and meta[key] != doc.get(key):
            raise TapeError(f"portable metadata and outer {key} disagree")
        meta[key] = doc.get(key)

    tape = {
        "query": query,
        "tokens": tokens,
        "positions": positions,
        "start_position": start,
        "decay": decay,
        "meta": meta,
    }
    tape["recurrence"] = _check_recurrence(meta, tape)
    tape["checkpoint"] = _check_checkpoint(meta, None)
    return tape


def roundtrip_check(original, restored, *, strict=True):
    """Return True when two tapes are bit-identical in payload and metadata.

    With ``strict=False`` only the numeric payload is compared.
    """
    for key in ("query", "tokens", "positions"):
        a, b = np.asarray(original[key]), np.asarray(restored[key])
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            return False
    da, db = original.get("decay"), restored.get("decay")
    if (da is None) != (db is None):
        return False
    if da is not None and not np.array_equal(np.asarray(da), np.asarray(db)):
        return False
    if strict:
        if original["checkpoint"] != restored["checkpoint"]:
            return False
        if original["recurrence"] != restored["recurrence"]:
            return False
        if int(original["start_position"]) != int(restored["start_position"]):
            return False
    return True


# --------------------------------------------------------------------------
# quality controls
# --------------------------------------------------------------------------


def quality_report(tape, *, rms_floor=1e-6, dup_ratio_warn=0.5):
    """Cheap sanity statistics for an already-validated tape.

    Reports structural facts plus a ``warnings`` list for the degenerate cases
    that usually mean the capture hook misfired (all-zero rows, collapsed
    head-space, a tape that is one token repeated, float16 saturation).
    """
    query = np.asarray(tape["query"]).astype(np.float32, copy=False)
    tokens = np.asarray(tape["tokens"])
    n_tokens, n_heads, head_dim = (int(x) for x in query.shape)
    warnings = []

    if n_tokens == 0:
        return {
            "n_tokens": 0,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "query_rms": 0.0,
            "zero_rows": 0,
            "unique_tokens": 0,
            "warnings": ["tape is empty"],
        }

    row_rms = np.sqrt(np.mean(query.reshape(n_tokens, -1) ** 2, axis=1))
    zero_rows = int(np.count_nonzero(row_rms < rms_floor))
    overall_rms = float(np.sqrt(np.mean(query.astype(np.float64) ** 2)))
    unique_tokens = int(np.unique(tokens).size)

    if zero_rows:
        warnings.append(f"{zero_rows}/{n_tokens} query rows are ~zero")
    if overall_rms < rms_floor:
        warnings.append("whole-tape RMS is ~zero; capture probably misfired")
    if not math.isfinite(overall_rms):
        warnings.append("non-finite energy in query tape")
    if n_tokens > 1 and unique_tokens / n_tokens < (1.0 - dup_ratio_warn):
        warnings.append(f"low token diversity: {unique_tokens} unique of {n_tokens}")
    if np.asarray(tape["query"]).dtype == np.float16:
        sat = int(np.count_nonzero(np.abs(query) >= 65504.0))
        if sat:
            warnings.append(f"{sat} float16 values at saturation")
    if tape.get("decay") is not None:
        d = np.asarray(tape["decay"]).astype(np.float64, copy=False)
        if float(d.min()) < 1e-4:
            warnings.append("decay near 0: recurrence state collapses in one step")

    return {
        "n_tokens": n_tokens,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "checkpoint": tape.get("checkpoint"),
        "recurrence": tape.get("recurrence"),
        "start_position": int(tape.get("start_position", 0)),
        "query_rms": overall_rms,
        "row_rms_min": float(row_rms.min()),
        "row_rms_max": float(row_rms.max()),
        "zero_rows": zero_rows,
        "unique_tokens": unique_tokens,
        "warnings": warnings,
    }


def load_audit_effective_queries(
    path,
    prefix,
    *,
    checkpoint,
    observed_checkpoint,
    max_archive_bytes=MAX_ARCHIVE_BYTES,
    max_decoded_bytes=MAX_DECODED_BYTES,
):
    """Pull recorded Qwen GDN queries back to the state at the tape boundary.

    Existing audit archives split arrays by observed case, layer and head.
    They have no token-ID axis. Callers supply the observed checkpoint from
    the audit receipt and a separately expected identity.
    """
    if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", prefix):
        raise TapeError("invalid Qwen audit array prefix")
    if not checkpoint or observed_checkpoint != checkpoint:
        raise TapeError("audit receipt checkpoint does not match expected identity")
    fields = ("query", "key", "retention", "strength")
    with _open_npz(path, max_archive_bytes, max_decoded_bytes) as archive:
        if not all(f"{prefix}_{field}" in archive.files for field in fields):
            raise TapeError("incomplete Qwen audit operand group")
        query, key, decay, beta = (archive[f"{prefix}_{field}"] for field in fields)
    for field, array in zip(fields, (query, key, decay, beta), strict=True):
        _check_dtype(array, field, _QUERY_DTYPES)
        if not np.isfinite(array).all():
            raise TapeError(f"{field}: nonfinite audit operand")
    if (
        query.ndim != 2
        or key.shape != query.shape
        or not 1 <= query.shape[0] <= 8192
        or not 1 <= query.shape[1] <= MAX_HEAD_DIM
        or (decay.shape != (len(query),) or beta.shape != (len(query),))
    ):
        raise TapeError(
            "Qwen audit operand shapes do not agree or exceed the reference horizon"
        )
    if np.any((decay < 0) | (decay > 1)) or np.any((beta < 0) | (beta > 1)):
        raise TapeError("invalid Qwen audit decay or write strength")
    # Reuse the audited recurrence.  These are boundary addresses, not GPU
    # activations and not predictions under a recomputed future operator.
    from visuaml.fast_weights.algebra import effective_queries

    return effective_queries(
        key.astype(np.float64), decay, beta, query.astype(np.float64)
    )
