"""VisuaML fast-weight snapshot library.

Portable, pickle-free snapshots of recurrent (fast-weight) NumPy state.

The container is a self-describing byte blob::

    MAGIC | u32 header_len | canonical-JSON header | sha256(prefix) | payload

The payload is the raw little-endian buffer of every state array (optionally
zlib-compressed), never a pickle.  All metadata is canonical JSON so that the
same state, timestamp, and ABI produce the same bytes. Nothing executes a model,
imports optional dependencies, or reads files other than the snapshot itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import tempfile
import time
import zlib

import numpy as np

MAGIC = b"VMSNAP1\n"
FORMAT_VERSION = 1

_LEN_FMT = "<I"
_LEN_SIZE = struct.calcsize(_LEN_FMT)
_DIGEST_SIZE = hashlib.sha256().digest_size

# Hard limits (defensive: bound work done on untrusted input).
MAX_HEADER_BYTES = 64 * 1024
MAX_ENTRIES = 64
MAX_DIMS = 4
MAX_DIM = 1 << 22
MAX_ELEMENTS = 8 << 20
MAX_RAW_BYTES = 64 * 1024 * 1024
MAX_STORED_BYTES = MAX_RAW_BYTES
MAX_BLOB_BYTES = len(MAGIC) + _LEN_SIZE + MAX_HEADER_BYTES + _DIGEST_SIZE + MAX_STORED_BYTES
MAX_FUTURE_SECONDS = 60.0
MAX_TIMESTAMP_NS = (1 << 63) - 1

ALLOWED_DTYPES = frozenset(
    ("bool", "uint8", "int8", "int16", "int32", "int64", "float16", "float32", "float64")
)

_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_.\-]{0,63}\Z")
_ID_RE = re.compile(r"\A[A-Za-z0-9_.:\-]{1,128}\Z")

_HEADER_KEYS = frozenset(
    (
        "format",
        "checkpoint_id",
        "tokenizer_id",
        "request_version",
        "created_ns",
        "abi",
        "codec",
        "raw_bytes",
        "stored_bytes",
        "payload_sha256",
        "entries",
    )
)
_ENTRY_KEYS = frozenset(("name", "dtype", "shape", "offset", "nbytes"))
_ABI_KEYS = frozenset(("byteorder", "pointer_size", "numpy_major", "payload_byteorder"))


class SnapshotError(Exception):
    """Base class for every snapshot failure."""


class ValidationError(SnapshotError):
    """Caller-supplied state or metadata is not acceptable."""


class LimitExceeded(SnapshotError):
    """A size, count or compression limit was exceeded."""


class IntegrityError(SnapshotError):
    """The container is malformed or its digest does not verify."""


class AbiMismatch(SnapshotError):
    """The snapshot was produced for an incompatible ABI."""


class StaleSnapshotError(SnapshotError):
    """The snapshot is too old, from the future, or for another request."""


def _canonical_json(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def native_abi() -> dict:
    """Canonical description of this interpreter's native numeric ABI."""
    return {
        "byteorder": sys.byteorder,
        "pointer_size": struct.calcsize("P"),
        "numpy_major": int(np.__version__.split(".")[0]),
        "payload_byteorder": "little",
    }


def _check_id(value, what: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValidationError(f"invalid {what}: {value!r}")
    return value


def _check_request_version(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 1 << 31:
        raise ValidationError(f"invalid request_version: {value!r}")
    return int(value)


def _check_name(name) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValidationError(f"invalid state name: {name!r}")
    return name


def as_safe_array(obj, *, name: str = "array", dtype=None, writeable: bool = False):
    """Safe NumPy external-call boundary.

    Converts caller-supplied data into a base-class, C-contiguous, native-order
    array of an allowed numeric dtype, with exact dtype checking (when `dtype`
    is given), dimension/size limits and a finite-value check.  The result is a
    private copy; by default it is returned read-only so callers cannot mutate
    snapshot state through an alias.
    """
    if isinstance(obj, (bytes, bytearray, memoryview, str)):
        raise ValidationError(f"{name}: raw buffers are not accepted as state")
    arr = np.asarray(obj)  # subok=False: no ndarray subclasses, never unpickles
    if arr.dtype.hasobject or arr.dtype.name not in ALLOWED_DTYPES:
        raise ValidationError(f"{name}: unsupported dtype {arr.dtype!r}")
    if dtype is not None:
        want = np.dtype(dtype)
        if arr.dtype != want:
            raise ValidationError(f"{name}: expected dtype {want.name}, got {arr.dtype.name}")
    if arr.ndim == 0 or arr.ndim > MAX_DIMS:
        raise ValidationError(f"{name}: expected 1..{MAX_DIMS} dimensions, got {arr.ndim}")
    if any(d <= 0 or d > MAX_DIM for d in arr.shape):
        raise LimitExceeded(f"{name}: shape {arr.shape} out of range")
    if arr.size > MAX_ELEMENTS:
        raise LimitExceeded(f"{name}: {arr.size} elements exceeds {MAX_ELEMENTS}")
    out = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("="))
    if out is arr or out.base is arr or not out.flags.owndata:
        out = out.copy(order="C")
    if out.dtype.kind == "f" and not np.isfinite(out).all():
        raise ValidationError(f"{name}: contains NaN or infinity")
    out.flags.writeable = bool(writeable)
    return out


def _normalize_state(state) -> dict:
    if not isinstance(state, dict):
        raise ValidationError("state must be a dict of name -> array")
    if not state:
        raise ValidationError("state must contain at least one array")
    if len(state) > MAX_ENTRIES:
        raise LimitExceeded(f"{len(state)} entries exceeds {MAX_ENTRIES}")
    names = sorted(_check_name(key) for key in state)
    out = {}
    count = nbytes = 0
    for name in names:
        array = as_safe_array(state[name], name=name)
        count += array.size
        nbytes += array.nbytes
        if count > MAX_ELEMENTS or nbytes > MAX_RAW_BYTES:
            raise LimitExceeded("snapshot state exceeds the total size limit")
        out[name] = array
    return out


def _valid_timestamp(value):
    return type(value) is int and 0 <= value <= MAX_TIMESTAMP_NS


def encode_snapshot(
    state,
    *,
    checkpoint_id: str,
    tokenizer_id: str,
    request_version: int,
    created_ns: int = None,
    compress: bool = True,
) -> bytes:
    """Serialize `state` into a verified, pickle-free snapshot blob."""
    arrays = _normalize_state(state)
    checkpoint_id = _check_id(checkpoint_id, "checkpoint_id")
    tokenizer_id = _check_id(tokenizer_id, "tokenizer_id")
    request_version = _check_request_version(request_version)
    if created_ns is None:
        created_ns = time.time_ns()
    if not _valid_timestamp(created_ns):
        raise ValidationError("created_ns must be a non-negative 63-bit nanosecond timestamp")
    if type(compress) is not bool:
        raise ValidationError("compress must be a boolean")

    entries = []
    chunks = []
    offset = 0
    for name, arr in arrays.items():
        little = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        buf = little.tobytes("C")
        if len(buf) != arr.nbytes:
            raise ValidationError(f"{name}: inconsistent buffer length")
        entries.append(
            {
                "name": name,
                "dtype": arr.dtype.name,
                "shape": [int(d) for d in arr.shape],
                "offset": offset,
                "nbytes": len(buf),
            }
        )
        chunks.append(buf)
        offset += len(buf)

    raw = b"".join(chunks)
    stored = zlib.compress(raw, 6) if compress else raw
    codec = "zlib" if compress else "raw"
    if len(stored) >= len(raw):  # never pay for compression that does not help
        stored, codec = raw, "raw"
    if len(stored) > MAX_STORED_BYTES:
        raise LimitExceeded("stored payload too large")

    header = {
        "format": FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer_id": tokenizer_id,
        "request_version": request_version,
        "created_ns": int(created_ns),
        "abi": native_abi(),
        "codec": codec,
        "raw_bytes": len(raw),
        "stored_bytes": len(stored),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "entries": entries,
    }
    header_bytes = _canonical_json(header)
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise LimitExceeded("header too large")
    prefix = MAGIC + struct.pack(_LEN_FMT, len(header_bytes)) + header_bytes
    return prefix + hashlib.sha256(prefix).digest() + stored


def _validate_header(header) -> dict:
    if not isinstance(header, dict) or set(header) != _HEADER_KEYS:
        raise IntegrityError("header has unexpected fields")
    if type(header["format"]) is not int or header["format"] != FORMAT_VERSION:
        raise IntegrityError(f"unsupported format version {header['format']!r}")
    _check_id(header["checkpoint_id"], "checkpoint_id")
    _check_id(header["tokenizer_id"], "tokenizer_id")
    _check_request_version(header["request_version"])
    abi = header["abi"]
    if not isinstance(abi, dict) or set(abi) != _ABI_KEYS:
        raise AbiMismatch("missing or malformed ABI metadata")
    if abi["payload_byteorder"] != "little" or abi["byteorder"] not in ("little", "big"):
        raise AbiMismatch("invalid ABI byte order")
    if type(abi["pointer_size"]) is not int or abi["pointer_size"] not in (4, 8):
        raise AbiMismatch("invalid ABI pointer size")
    if type(abi["numpy_major"]) is not int or abi["numpy_major"] < 1:
        raise AbiMismatch("invalid ABI NumPy major version")
    if header["codec"] not in ("raw", "zlib"):
        raise IntegrityError(f"unsupported codec {header['codec']!r}")
    for key, limit in (("raw_bytes", MAX_RAW_BYTES), ("stored_bytes", MAX_STORED_BYTES)):
        value = header[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise IntegrityError(f"invalid {key}")
        if value > limit:
            raise LimitExceeded(f"{key} exceeds {limit}")
    digest = header["payload_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise IntegrityError("invalid payload digest")
    entries = header["entries"]
    if not isinstance(entries, list) or not entries:
        raise IntegrityError("snapshot has no entries")
    if len(entries) > MAX_ENTRIES:
        raise LimitExceeded(f"{len(entries)} entries exceeds {MAX_ENTRIES}")

    offset = 0
    seen = set()
    total_elements = 0
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
            raise IntegrityError("entry has unexpected fields")
        name = _check_name(entry["name"])
        if name in seen:
            raise IntegrityError(f"duplicate entry {name!r}")
        seen.add(name)
        dtype_name = entry["dtype"]
        if not isinstance(dtype_name, str) or dtype_name not in ALLOWED_DTYPES:
            raise ValidationError(f"{name}: unsupported dtype {dtype_name!r}")
        shape = entry["shape"]
        if not isinstance(shape, list) or not 1 <= len(shape) <= MAX_DIMS:
            raise ValidationError(f"{name}: expected 1..{MAX_DIMS} dimensions")
        count = 1
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or not 0 < dim <= MAX_DIM:
                raise LimitExceeded(f"{name}: dimension {dim!r} out of range")
            count *= dim
        total_elements += count
        if total_elements > MAX_ELEMENTS:
            raise LimitExceeded(f"snapshot exceeds {MAX_ELEMENTS} elements")
        nbytes = count * np.dtype(dtype_name).itemsize
        if type(entry["offset"]) is not int or type(entry["nbytes"]) is not int or (
            entry["offset"], entry["nbytes"]
        ) != (offset, nbytes):
            raise IntegrityError(f"{name}: entry layout is inconsistent")
        offset += nbytes
    if offset != header["raw_bytes"]:
        raise IntegrityError("entry layout does not cover the payload")
    return header


def _decompress(stored: bytes, header: dict) -> bytes:
    raw_bytes = header["raw_bytes"]
    if header["codec"] == "raw":
        raw = stored
    else:
        obj = zlib.decompressobj()
        try:
            raw = obj.decompress(stored, raw_bytes + 1)
        except zlib.error as exc:
            raise IntegrityError("malformed compressed payload") from exc
        if len(raw) > raw_bytes or obj.unconsumed_tail:
            raise LimitExceeded("compressed payload expands beyond declared size")
        if not obj.eof or obj.unused_data:
            raise IntegrityError("compressed payload is truncated or has trailing data")
    if len(raw) != raw_bytes:
        raise IntegrityError("payload length does not match header")
    if hashlib.sha256(raw).hexdigest() != header["payload_sha256"]:
        raise IntegrityError("payload digest mismatch")
    return raw


def _check_freshness(header: dict, max_age_s, now_ns: int) -> None:
    created_ns = header["created_ns"]
    if not _valid_timestamp(created_ns):
        raise IntegrityError("invalid created_ns")
    if not _valid_timestamp(now_ns):
        raise ValidationError("now_ns must be a non-negative 63-bit nanosecond timestamp")
    if max_age_s is not None:
        if isinstance(max_age_s, bool) or not isinstance(max_age_s, (int, float, np.integer, np.floating)):
            raise ValidationError("max_age_s must be a finite non-negative number")
        try:
            max_age_s = float(max_age_s)
        except OverflowError as exc:
            raise ValidationError("max_age_s must be a finite non-negative number") from exc
        if not math.isfinite(max_age_s) or max_age_s < 0:
            raise ValidationError("max_age_s must be a finite non-negative number")
    age_s = (now_ns - created_ns) / 1e9
    if age_s < -MAX_FUTURE_SECONDS:
        raise StaleSnapshotError("snapshot timestamp is in the future")
    if max_age_s is not None and age_s > max_age_s:
        raise StaleSnapshotError(f"snapshot is stale ({age_s:.3f}s > {max_age_s:.3f}s)")


def decode_snapshot(
    blob,
    *,
    checkpoint_id: str,
    tokenizer_id: str,
    request_version: int,
    max_age_s=None,
    expect=None,
    strict_abi: bool = False,
    now_ns: int = None,
):
    """Verify `blob` and return `(state, header)`; raises on any problem.

    Every check (digest, limits, identity, freshness, exact dtype/shape, finite
    values) completes before any array is handed back, so a caller can never
    observe a partially restored state.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise IntegrityError("snapshot blob must be bytes")
    size = blob.nbytes if isinstance(blob, memoryview) else len(blob)
    if size > MAX_BLOB_BYTES:
        raise LimitExceeded("snapshot blob too large")
    if not isinstance(blob, bytes):
        blob = bytes(blob)
    if type(strict_abi) is not bool:
        raise ValidationError("strict_abi must be a boolean")
    fixed = len(MAGIC) + _LEN_SIZE
    if len(blob) < fixed + _DIGEST_SIZE or not blob.startswith(MAGIC):
        raise IntegrityError("not a VisuaML snapshot")
    (header_len,) = struct.unpack(_LEN_FMT, blob[len(MAGIC) : fixed])
    if header_len > MAX_HEADER_BYTES:
        raise LimitExceeded("header too large")
    end = fixed + header_len
    if len(blob) < end + _DIGEST_SIZE:
        raise IntegrityError("truncated snapshot")
    if hashlib.sha256(blob[:end]).digest() != blob[end : end + _DIGEST_SIZE]:
        raise IntegrityError("header digest mismatch")
    try:
        header = json.loads(blob[fixed:end].decode("ascii"))
        if _canonical_json(header) != blob[fixed:end]:
            raise ValueError("expected canonical snapshot JSON")
    except (ValueError, RecursionError) as exc:
        raise IntegrityError(f"unreadable header: {exc}") from None
    header = _validate_header(header)

    stored = blob[end + _DIGEST_SIZE :]
    if len(stored) != header["stored_bytes"]:
        raise IntegrityError("stored payload length does not match header")

    if header["checkpoint_id"] != _check_id(checkpoint_id, "checkpoint_id"):
        raise StaleSnapshotError("snapshot is for a different checkpoint")
    if header["tokenizer_id"] != _check_id(tokenizer_id, "tokenizer_id"):
        raise StaleSnapshotError("snapshot is for a different tokenizer")
    if header["request_version"] != _check_request_version(request_version):
        raise StaleSnapshotError("snapshot is for a different request version")
    if strict_abi and header["abi"] != native_abi():
        raise AbiMismatch("snapshot ABI differs from the native ABI")
    _check_freshness(header, max_age_s, time.time_ns() if now_ns is None else now_ns)

    if expect is not None:
        if not isinstance(expect, dict):
            raise ValidationError("expect must be a dict of name -> (dtype, shape)")
        names = {entry["name"] for entry in header["entries"]}
        if names != set(expect):
            raise ValidationError(f"state names {sorted(names)} != expected {sorted(expect)}")
        for entry in header["entries"]:
            name = entry["name"]
            specification = expect[name]
            if not isinstance(specification, (tuple, list)) or len(specification) != 2:
                raise ValidationError(f"{name}: expected a dtype and shape")
            want_dtype, want_shape = specification
            try:
                dtype = np.dtype(want_dtype) if want_dtype is not None else None
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"{name}: invalid expected dtype") from exc
            if dtype != np.dtype(entry["dtype"]):
                raise ValidationError(f"{name}: expected dtype {dtype}, got {entry['dtype']}")
            if not isinstance(want_shape, (tuple, list)) or any(
                isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim <= 0
                for dim in want_shape
            ):
                raise ValidationError(f"{name}: expected shape must contain positive integer dimensions")
            if tuple(want_shape) != tuple(entry["shape"]):
                raise ValidationError(
                    f"{entry['name']}: expected shape {tuple(want_shape)}, "
                    f"got {tuple(entry['shape'])}"
                )

    raw = _decompress(stored, header)
    state = {}
    for entry in header["entries"]:
        name = entry["name"]
        dtype = np.dtype(entry["dtype"])
        chunk = raw[entry["offset"] : entry["offset"] + entry["nbytes"]]
        arr = np.frombuffer(chunk, dtype=dtype.newbyteorder("<")).reshape(tuple(entry["shape"]))
        arr = np.ascontiguousarray(arr, dtype=dtype.newbyteorder("=")).copy(order="C")
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise ValidationError(f"{name}: contains NaN or infinity")
        arr.flags.writeable = False
        state[name] = arr
    return state, header


def restore_into(target, blob, **kwargs) -> dict:
    """Decode `blob` and publish it into `target` only if everything verifies.

    `target` is left untouched when any check fails (no partial restore).
    """
    if type(target) is not dict:
        raise ValidationError("target must be a plain dict")
    state, header = decode_snapshot(blob, **kwargs)
    target.update(state)  # single, post-validation publish
    return header


def _atomic_write(path, blob: bytes) -> None:
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".vmsnap-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb", closefd=True) as handle:
            if os.name == "posix":
                os.fchmod(handle.fileno(), 0o600)
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _read_blob(path) -> bytes:
    path = os.fspath(path)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    before = None
    if not nofollow:
        # Windows lacks O_NOFOLLOW. Reject obvious links/reparse points and
        # confirm the opened object is the inspected file. The containing
        # directory still needs a trusted ACL.
        before = os.lstat(path)
        reparse = getattr(before, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if reparse or not stat.S_ISREG(before.st_mode):
            raise IntegrityError("snapshot path is not a regular file")
    flags = os.O_RDONLY | nofollow | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (before is not None and not os.path.samestat(before, info)):
            raise IntegrityError("snapshot path did not open the expected regular file")
        if info.st_size > MAX_BLOB_BYTES:
            raise LimitExceeded("snapshot file too large")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BLOB_BYTES:
                raise LimitExceeded("snapshot file too large")
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks)


def write_snapshot(path, state, **kwargs) -> int:
    """Encode and atomically replace a file inside a trusted directory.

    POSIX files receive mode 0600. Windows files inherit directory ACLs;
    callers handling private data must supply a directory with a private ACL.
    """
    blob = encode_snapshot(state, **kwargs)
    _atomic_write(path, blob)
    return len(blob)


def read_snapshot(path, **kwargs):
    """Read and verify the snapshot at `path` from a trusted directory."""
    return decode_snapshot(_read_blob(path), **kwargs)


__all__ = [
    "AbiMismatch",
    "ALLOWED_DTYPES",
    "IntegrityError",
    "LimitExceeded",
    "SnapshotError",
    "StaleSnapshotError",
    "ValidationError",
    "as_safe_array",
    "decode_snapshot",
    "encode_snapshot",
    "native_abi",
    "read_snapshot",
    "restore_into",
    "write_snapshot",
]
