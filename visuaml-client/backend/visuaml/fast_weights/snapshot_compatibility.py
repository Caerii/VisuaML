"""VisuaML fast-weight snapshot compatibility."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping

import numpy as np

from .snapshots import ALLOWED_DTYPES

NATIVE_RECURRENT_KINDS = frozenset({"native_recurrent", "native-recurrent"})
CPU_DEVICES = frozenset({"cpu", "cpu:0"})

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass
class CompatibilityReport:
    """Result of a snapshot/runtime compatibility check.

    ``hard_failures`` are definite mismatches; ``unresolved`` are identity
    claims that could not be confirmed either way (missing evidence).
    """

    hard_failures: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)

    @property
    def compatible(self) -> bool:
        """True only when nothing failed and nothing is unproven."""
        return not self.hard_failures and not self.unresolved

    def fail(self, message: str) -> None:
        self.hard_failures.append(message)

    def unknown(self, message: str) -> None:
        self.unresolved.append(message)


def _get(mapping: Mapping[str, Any], key: str) -> Any:
    return mapping.get(key) if isinstance(mapping, Mapping) else None


def _evidence(report, label, raw, validate):
    if raw is None:
        report.unknown(f"{label}: not supplied")
    elif not validate(raw):
        report.fail(f"{label}: malformed value")
    else:
        return raw
    return None


def _text(value):
    return type(value) is str and bool(value)


def _nonnegative(value):
    return type(value) is int and value >= 0


def _positive(value):
    return type(value) is int and value > 0


def _check_identity(report, label, got, want):
    validate = (lambda value: _text(value) and _SHA256.fullmatch(value) is not None) if label.endswith("_hash") else _text
    got = _evidence(report, f"snapshot.{label}", got, validate)
    want = _evidence(report, f"expected.{label}", want, validate)
    if got is not None and want is not None and got != want:
        report.fail(f"{label}: snapshot and expected identities differ")


def check_device(report: CompatibilityReport, snapshot: Mapping[str, Any]) -> None:
    """Native recurrent buffers are only replayable on CPU."""
    device = _get(snapshot, "device")
    if device is None:
        report.unknown("device: snapshot does not record a device")
        return
    normalized = device.strip().lower() if _text(device) else None
    if normalized not in CPU_DEVICES:
        report.fail(f"device: {device!r} is not CPU-only (native recurrent buffers are CPU-only)")


def check_buffer_kind(report: CompatibilityReport, snapshot: Mapping[str, Any]) -> None:
    kind = _get(snapshot, "buffer_kind")
    if kind is None:
        report.unknown("buffer_kind: snapshot does not record a buffer kind")
    elif not _text(kind) or kind.strip().lower() not in NATIVE_RECURRENT_KINDS:
        report.fail(f"buffer_kind: {kind!r} is not a native recurrent buffer")


def check_boundary(
    report: CompatibilityReport,
    snapshot: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    """Token position must sit on a real context/token boundary."""
    position = _evidence(report, "snapshot.token_position", _get(snapshot, "token_position"), _nonnegative)
    aligned = _evidence(report, "expected.token_position", _get(expected, "token_position"), _nonnegative)
    limit = _evidence(report, "expected.context_length", _get(expected, "context_length"), _nonnegative)
    source_limit = _evidence(report, "snapshot.context_length", _get(snapshot, "context_length"), _nonnegative)
    boundary = _evidence(report, "expected.token_boundary", _get(expected, "token_boundary"), _positive)
    if limit is not None and source_limit is not None and limit != source_limit:
        report.fail("context_length: snapshot and expected lengths differ")
    if position is not None and aligned is not None and position != aligned:
        report.fail("token_position: snapshot is at a different token boundary")
    if position is not None and boundary is not None and position % boundary:
        report.fail("token_position: not aligned to token boundary")
    if position is not None and limit is not None and position > limit:
        report.fail("token_position: exceeds context length")


def _axes(value):
    return (type(value) in (tuple, list) and len(value) > 0
            and all(_text(axis) for axis in value) and len(set(value)) == len(value))


def check_axes(report: CompatibilityReport, snapshot: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    got = _evidence(report, "snapshot.axes", _get(snapshot, "axes"), _axes)
    want = _evidence(report, "expected.axes", _get(expected, "axes"), _axes)
    if got is not None and want is not None and tuple(got) != tuple(want):
        report.fail("axes: snapshot and expected axis order differ")


def _numeric_dtype(raw):
    try:
        dtype = np.dtype(raw)
    except (TypeError, ValueError):
        return None
    return dtype if dtype.name in ALLOWED_DTYPES else None


def _shape(value):
    return type(value) in (tuple, list) and len(value) > 0 and all(_positive(dim) for dim in value)


def check_array(report: CompatibilityReport, snapshot: Mapping[str, Any], expected: Mapping[str, Any],
                *, buffer=None) -> None:
    """Check numeric metadata and verify the actual ndarray when supplied."""
    dtype, shape = None, None
    for label, mapping in (("snapshot", snapshot), ("expected", expected)):
        checked = _evidence(report, f"{label}.dtype", _get(mapping, "dtype"), lambda raw: _numeric_dtype(raw) is not None)
        checked_shape = _evidence(report, f"{label}.shape", _get(mapping, "shape"), _shape)
        axes = _get(mapping, "axes")
        if _axes(axes) and checked_shape is not None and len(axes) != len(checked_shape):
            report.fail(f"{label}: axis names and shape ranks differ")
        if label == "snapshot":
            dtype = _numeric_dtype(checked) if checked is not None else None
            shape = tuple(checked_shape) if checked_shape is not None else None
        else:
            if dtype is not None and checked is not None and dtype != _numeric_dtype(checked):
                report.fail("dtype: snapshot and expected numeric dtype differ")
            if shape is not None and checked_shape is not None and shape != tuple(checked_shape):
                report.fail("shape: snapshot and expected dimensions differ")
    if buffer is None:
        return
    if type(buffer) is not np.ndarray:
        report.fail("buffer: expected a CPU NumPy array")
        return
    if dtype is not None and buffer.dtype != dtype:
        report.fail("buffer: actual array dtype differs from snapshot")
    if shape is not None and buffer.shape != shape:
        report.fail("buffer: actual array dimensions differ from snapshot")


def check_backend_revision(
    report: CompatibilityReport,
    snapshot: Mapping[str, Any],
    allowed_revisions: Iterable[Any] | None,
) -> None:
    revision = _evidence(report, "snapshot.backend_revision", _get(snapshot, "backend_revision"), _text)
    if allowed_revisions is None:
        report.unknown("backend_revision: no allowable revisions supplied")
        return
    if isinstance(allowed_revisions, (str, bytes)):
        report.fail("backend_revision: expected a collection of allowed identities")
        return
    try:
        allowed = tuple(allowed_revisions)
    except TypeError:
        report.fail("backend_revision: expected a collection of allowed identities")
        return
    if not allowed:
        report.unknown("backend_revision: no allowable revisions supplied")
    elif not all(_text(item) for item in allowed):
        report.fail("backend_revision: allowlist includes a malformed identity")
    elif revision is not None and revision not in allowed:
        report.fail("backend_revision: snapshot revision is outside the allowlist")


def check_snapshot_compatibility(
    snapshot: Mapping[str, Any],
    expected: Mapping[str, Any],
    allowed_backend_revisions: Iterable[Any] | None = None,
    *,
    buffer=None,
) -> CompatibilityReport:
    """Check a CPU-only native recurrent buffer snapshot against ``expected``.

    Returns a :class:`CompatibilityReport` separating hard failures from
    unresolved identity evidence. Identity checks (checkpoint, tokenizer)
    compare declared checkpoint, tokenizer and context identities exactly.
    Missing evidence is unresolved. Invalid or conflicting evidence is a
    hard failure. A supplied `buffer` is checked against metadata; this
    routine does not authenticate external identity declarations.
    """
    report = CompatibilityReport()
    if not isinstance(snapshot, Mapping):
        report.fail(f"snapshot: expected a mapping, got {type(snapshot).__name__}")
        return report
    if not isinstance(expected, Mapping):
        report.fail(f"expected: expected a mapping, got {type(expected).__name__}")
        return report

    check_device(report, snapshot)
    check_buffer_kind(report, snapshot)
    for field in ("checkpoint_id", "tokenizer_id", "tokenizer_hash", "context_hash"):
        _check_identity(report, field, _get(snapshot, field), _get(expected, field))
    check_boundary(report, snapshot, expected)
    check_axes(report, snapshot, expected)
    check_array(report, snapshot, expected, buffer=buffer)
    if allowed_backend_revisions is None:
        allowed_backend_revisions = _get(expected, "allowed_backend_revisions")
    check_backend_revision(report, snapshot, allowed_backend_revisions)
    return report


__all__ = [
    "NATIVE_RECURRENT_KINDS",
    "CPU_DEVICES",
    "CompatibilityReport",
    "check_device",
    "check_buffer_kind",
    "check_boundary",
    "check_axes",
    "check_array",
    "check_backend_revision",
    "check_snapshot_compatibility",
]
