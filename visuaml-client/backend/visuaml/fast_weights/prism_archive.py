"""VisuaML fast-weight prism archive.

Reads *bounded* Prism gated-delta JSONL captures into typed NumPy arrays.
Pure Python + NumPy: no C DLL, no GPU, no network, no subprocesses.

Capture format
--------------
A capture is UTF-8 JSONL.  Blank lines are ignored.  An optional first
record may be a header::

    {"type": "header", "encoding": "raw", "layout": "token-major",
     "beta_transform": "sigmoid", "layers": 2, "tokens": 4, "heads": 8}

Every other line is one gate record for a single (layer, token, head)::

    raw:        {"layer":0,"token":0,"head":0,"a_raw":-1.5,"b_raw":0.25,
                 "a_log":0.0,"dt_bias":0.0}
    processed:  {"layer":0,"token":0,"head":0,"retention":0.81,"beta":0.56}

Encoding (explicit, never guessed)
----------------------------------
``encoding="raw"``        gates are pre-activation logits::

    s         = softplus(a_raw + dt_bias)
    retention = exp(-exp(a_log) * s)          -> (0, 1]
    beta      = beta_transform(b_raw)

  where ``beta_transform`` is one of ``"sigmoid"`` (default, -> (0, 1)),
  ``"double-sigmoid"`` (-> (0, 2)) or ``"softplus"`` (-> (0, inf)).

``encoding="processed"``  records already carry post-softplus ``retention``
  and ``beta``; they are range-checked and copied, never re-transformed.
  With no explicit ``beta_transform`` and no header the beta range check
  falls back to the widest band, ``[0, 2]``.

The encoding is taken from (in order) the ``encoding=`` argument, the
header, then a per-record ``"encoding"`` field; it must agree everywhere.

Validation
----------
* duplicates          - a repeated (layer, token, head) triple is an error
* head grouping       - every (layer, token) carries exactly heads 0..H-1
* layout              - ``token-major`` requires the records of each
                        (layer, token) to be contiguous with ascending
                        heads; ``head-major`` requires the records of each
                        (layer, head) to be contiguous with ascending tokens
* per-token completeness - every layer covers tokens 0..T-1 with no holes
* bounds              - byte, line-length, record-count and index limits

Entry points: :func:`load_prism_archive`, :func:`parse_prism_archive`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

__all__ = [
    "PrismArchiveError",
    "PrismFormatError",
    "PrismLimitError",
    "PrismValidationError",
    "PrismLimits",
    "PrismArchive",
    "parse_prism_archive",
    "load_prism_archive",
    "PrismNativeArchive",
    "load_native_prism_archive",
    "ENCODINGS",
    "LAYOUTS",
    "BETA_TRANSFORMS",
]

ENCODINGS = ("raw", "processed")
LAYOUTS = ("token-major", "head-major")
BETA_TRANSFORMS = ("sigmoid", "double-sigmoid", "softplus")

INDEX_DTYPE = np.int32
GATE_DTYPE = np.float32
_WORK_DTYPE = np.float64

#: Upper bound accepted for post-softplus beta per transform.
_BETA_MAX = {"sigmoid": 1.0, "double-sigmoid": 2.0, "softplus": np.inf}


class PrismArchiveError(Exception):
    """Base class for every prism archive failure."""


class PrismFormatError(PrismArchiveError):
    """A line is not well-formed JSON or lacks required typed fields."""


class PrismLimitError(PrismArchiveError):
    """A declared bound (bytes, records, index range) was exceeded."""


class PrismValidationError(PrismArchiveError):
    """The capture parsed but is not a consistent gated-delta grid."""


@dataclass(frozen=True)
class PrismLimits:
    """Hard bounds applied while reading; keeps a capture non-explosive."""

    max_bytes: int = 64 << 20
    max_line_bytes: int = 1 << 16
    max_records: int = 1 << 20
    max_layers: int = 256
    max_tokens: int = 1 << 16
    max_heads: int = 256

    def __post_init__(self) -> None:
        for name in (
            "max_bytes",
            "max_line_bytes",
            "max_records",
            "max_layers",
            "max_tokens",
            "max_heads",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"PrismLimits.{name} must be a positive int")


@dataclass(frozen=True)
class PrismArchive:
    """Dense gated-delta grid: ``[layer, token, head]`` float32 arrays."""

    retention: np.ndarray
    beta: np.ndarray
    n_layers: int
    n_tokens: int
    n_heads: int
    encoding: str
    layout: str
    beta_transform: str
    n_records: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_layers, self.n_tokens, self.n_heads)

    def layer(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(retention, beta)`` views of one layer: ``[token, head]``."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("layer index must be an int")
        if not 0 <= index < self.n_layers:
            raise IndexError(f"layer {index} out of range [0, {self.n_layers})")
        return self.retention[index], self.beta[index]


# --------------------------------------------------------------------------
# numerics (stable, float64 work precision)
# --------------------------------------------------------------------------


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(x, np.zeros_like(x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


# --------------------------------------------------------------------------
# scalar field helpers
# --------------------------------------------------------------------------


def _require_mapping(obj: Any, lineno: int) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise PrismFormatError(f"line {lineno}: expected a JSON object")
    for key in obj:
        if not isinstance(key, str):
            raise PrismFormatError(f"line {lineno}: non-string object key")
    return obj


def _index_field(rec: Mapping[str, Any], name: str, lineno: int, bound: int) -> int:
    if name not in rec:
        raise PrismFormatError(f"line {lineno}: missing {name!r}")
    value = rec[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise PrismFormatError(f"line {lineno}: {name!r} must be an int")
    if value < 0:
        raise PrismValidationError(f"line {lineno}: {name!r} must be >= 0")
    if value >= bound:
        raise PrismLimitError(f"line {lineno}: {name!r}={value} exceeds bound {bound}")
    return value


def _float_field(
    rec: Mapping[str, Any], name: str, lineno: int, default: float | None = None
) -> float:
    if name not in rec:
        if default is None:
            raise PrismFormatError(f"line {lineno}: missing {name!r}")
        return default
    value = rec[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PrismFormatError(f"line {lineno}: {name!r} must be a number")
    value = float(value)
    if not np.isfinite(value):
        raise PrismValidationError(f"line {lineno}: {name!r} is not finite")
    return value


def _choice(value: Any, allowed: tuple[str, ...], what: str, where: str) -> str:
    if not isinstance(value, str):
        raise PrismFormatError(f"{where}: {what} must be a string")
    if value not in allowed:
        raise PrismFormatError(
            f"{where}: unknown {what} {value!r}; expected one of {list(allowed)}"
        )
    return value


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------


def parse_prism_archive(
    lines: Iterable[str],
    *,
    encoding: str | None = None,
    layout: str | None = None,
    beta_transform: str | None = None,
    limits: PrismLimits | None = None,
) -> PrismArchive:
    """Parse JSONL ``lines`` into a validated :class:`PrismArchive`."""
    limits = limits or PrismLimits()
    if encoding is not None:
        encoding = _choice(encoding, ENCODINGS, "encoding", "argument")
    if layout is not None:
        layout = _choice(layout, LAYOUTS, "layout", "argument")
    if beta_transform is not None:
        beta_transform = _choice(
            beta_transform, BETA_TRANSFORMS, "beta_transform", "argument"
        )

    arg_encoding, arg_layout, arg_beta = encoding, layout, beta_transform
    declared: dict[str, int] = {}

    layers: list[int] = []
    tokens: list[int] = []
    heads: list[int] = []
    col_a: list[float] = []
    col_b: list[float] = []
    col_scale: list[float] = []
    col_bias: list[float] = []

    seen: set[tuple[int, int, int]] = set()
    total_bytes = 0
    header_seen = False

    for lineno, raw_line in enumerate(lines, start=1):
        if not isinstance(raw_line, str):
            raise PrismFormatError(f"line {lineno}: expected text, got non-str")
        line = raw_line.strip()
        nbytes = len(raw_line.encode("utf-8", "surrogatepass"))
        if nbytes > limits.max_line_bytes:
            raise PrismLimitError(
                f"line {lineno}: {nbytes} bytes exceeds max_line_bytes "
                f"{limits.max_line_bytes}"
            )
        total_bytes += nbytes
        if total_bytes > limits.max_bytes:
            raise PrismLimitError(
                f"line {lineno}: capture exceeds max_bytes {limits.max_bytes}"
            )
        if not line:
            continue

        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise PrismFormatError(f"line {lineno}: invalid JSON: {exc}") from None
        rec = _require_mapping(obj, lineno)

        if rec.get("type") == "header":
            if header_seen or layers:
                raise PrismFormatError(
                    f"line {lineno}: header must be the first record"
                )
            header_seen = True
            where = f"line {lineno} (header)"
            if "encoding" in rec:
                enc = _choice(rec["encoding"], ENCODINGS, "encoding", where)
                if arg_encoding is not None and enc != arg_encoding:
                    raise PrismValidationError(
                        f"{where}: encoding {enc!r} conflicts with argument "
                        f"{arg_encoding!r}"
                    )
                encoding = encoding or enc
            if "layout" in rec:
                lay = _choice(rec["layout"], LAYOUTS, "layout", where)
                if arg_layout is not None and lay != arg_layout:
                    raise PrismValidationError(
                        f"{where}: layout {lay!r} conflicts with argument "
                        f"{arg_layout!r}"
                    )
                layout = layout or lay
            if "beta_transform" in rec:
                bt = _choice(
                    rec["beta_transform"], BETA_TRANSFORMS, "beta_transform", where
                )
                if arg_beta is not None and bt != arg_beta:
                    raise PrismValidationError(
                        f"{where}: beta_transform {bt!r} conflicts with argument "
                        f"{arg_beta!r}"
                    )
                beta_transform = beta_transform or bt
            for name, bound in (
                ("layers", limits.max_layers),
                ("tokens", limits.max_tokens),
                ("heads", limits.max_heads),
            ):
                if name in rec:
                    declared[name] = _index_field(rec, name, lineno, bound + 1)
                    if declared[name] == 0:
                        raise PrismValidationError(
                            f"{where}: declared {name} must be >= 1"
                        )
            continue

        if "encoding" in rec:
            enc = _choice(rec["encoding"], ENCODINGS, "encoding", f"line {lineno}")
            if encoding is None:
                encoding = enc
            elif enc != encoding:
                raise PrismValidationError(
                    f"line {lineno}: encoding {enc!r} conflicts with {encoding!r}"
                )
        if encoding is None:
            raise PrismFormatError(
                f"line {lineno}: no encoding declared (argument, header or record)"
            )

        if len(layers) >= limits.max_records:
            raise PrismLimitError(
                f"line {lineno}: more than max_records {limits.max_records}"
            )

        layer = _index_field(rec, "layer", lineno, limits.max_layers)
        token = _index_field(rec, "token", lineno, limits.max_tokens)
        head = _index_field(rec, "head", lineno, limits.max_heads)
        key = (layer, token, head)
        if key in seen:
            raise PrismValidationError(
                f"line {lineno}: duplicate record for layer={layer} "
                f"token={token} head={head}"
            )
        seen.add(key)

        if encoding == "raw":
            a = _float_field(rec, "a_raw", lineno)
            b = _float_field(rec, "b_raw", lineno)
            scale = _float_field(rec, "a_log", lineno, 0.0)
            bias = _float_field(rec, "dt_bias", lineno, 0.0)
        else:
            a = _float_field(rec, "retention", lineno)
            b = _float_field(rec, "beta", lineno)
            scale = 0.0
            bias = 0.0

        layers.append(layer)
        tokens.append(token)
        heads.append(head)
        col_a.append(a)
        col_b.append(b)
        col_scale.append(scale)
        col_bias.append(bias)

    if not layers:
        raise PrismValidationError("capture contains no gate records")

    encoding = encoding or "raw"
    layout = layout or "token-major"
    beta_transform = beta_transform or "sigmoid"
    if encoding == "processed" and arg_beta is None and not header_seen:
        beta_transform = "double-sigmoid"  # widest processed range check

    layer_idx = np.asarray(layers, dtype=INDEX_DTYPE)
    token_idx = np.asarray(tokens, dtype=INDEX_DTYPE)
    head_idx = np.asarray(heads, dtype=INDEX_DTYPE)

    retention, beta = _derive_gates(
        np.asarray(col_a, dtype=_WORK_DTYPE),
        np.asarray(col_b, dtype=_WORK_DTYPE),
        np.asarray(col_scale, dtype=_WORK_DTYPE),
        np.asarray(col_bias, dtype=_WORK_DTYPE),
        encoding=encoding,
        beta_transform=beta_transform,
    )

    _validate_layout(layer_idx, token_idx, head_idx, layout)
    n_layers, n_tokens, n_heads = _validate_grid(
        layer_idx, token_idx, head_idx, declared
    )

    shape = (n_layers, n_tokens, n_heads)
    ret_grid = np.zeros(shape, dtype=GATE_DTYPE)
    beta_grid = np.zeros(shape, dtype=GATE_DTYPE)
    flat = (
        layer_idx.astype(np.int64) * (n_tokens * n_heads)
        + token_idx.astype(np.int64) * n_heads
        + head_idx.astype(np.int64)
    )
    ret_grid.reshape(-1)[flat] = retention.astype(GATE_DTYPE)
    beta_grid.reshape(-1)[flat] = beta.astype(GATE_DTYPE)
    ret_grid.flags.writeable = False
    beta_grid.flags.writeable = False

    return PrismArchive(
        retention=ret_grid,
        beta=beta_grid,
        n_layers=n_layers,
        n_tokens=n_tokens,
        n_heads=n_heads,
        encoding=encoding,
        layout=layout,
        beta_transform=beta_transform,
        n_records=int(layer_idx.size),
    )


def _derive_gates(
    a: np.ndarray,
    b: np.ndarray,
    scale: np.ndarray,
    bias: np.ndarray,
    *,
    encoding: str,
    beta_transform: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Map raw logits (or validate processed values) to retention and beta."""
    if encoding == "raw":
        decay = np.exp(scale) * _softplus(a + bias)
        retention = np.exp(-decay)
        if beta_transform == "sigmoid":
            beta = _sigmoid(b)
        elif beta_transform == "double-sigmoid":
            beta = 2.0 * _sigmoid(b)
        else:
            beta = _softplus(b)
    else:
        retention = a
        beta = b

    if (
        not np.all(np.isfinite(retention))
        or not np.all(np.isfinite(beta))
        or np.any(np.abs(beta) > np.finfo(GATE_DTYPE).max)
    ):
        raise PrismValidationError("derived gates contain non-finite values")
    if np.any(retention < 0.0) or np.any(retention > 1.0):
        raise PrismValidationError("retention outside [0, 1]")
    beta_max = _BETA_MAX[beta_transform]
    if np.any(beta < 0.0) or (np.isfinite(beta_max) and np.any(beta > beta_max)):
        raise PrismValidationError(
            f"beta outside [0, {beta_max}] for transform {beta_transform!r}"
        )
    return retention, beta


def _validate_layout(
    layer_idx: np.ndarray,
    token_idx: np.ndarray,
    head_idx: np.ndarray,
    layout: str,
) -> None:
    """Each group must be contiguous in file order with an ascending minor axis."""
    if layout == "token-major":
        group = list(zip(layer_idx.tolist(), token_idx.tolist()))
        minor = head_idx.tolist()
        minor_name, group_name = "head", "(layer, token)"
    else:
        group = list(zip(layer_idx.tolist(), head_idx.tolist()))
        minor = token_idx.tolist()
        minor_name, group_name = "token", "(layer, head)"

    closed: set[tuple[int, int]] = set()
    current: tuple[int, int] | None = None
    for position, key in enumerate(group):
        if key != current:
            if key in closed:
                raise PrismValidationError(
                    f"record {position + 1}: layout {layout!r} requires the "
                    f"records of {group_name}={key} to be contiguous"
                )
            if current is not None:
                closed.add(current)
            current = key
        elif minor[position] <= minor[position - 1]:
            raise PrismValidationError(
                f"record {position + 1}: layout {layout!r} requires ascending "
                f"{minor_name} within {group_name}={key}"
            )


def _validate_grid(
    layer_idx: np.ndarray,
    token_idx: np.ndarray,
    head_idx: np.ndarray,
    declared: Mapping[str, int],
) -> tuple[int, int, int]:
    """Check dense layer/token coverage and uniform head grouping."""
    n_layers = int(layer_idx.max()) + 1
    n_tokens = int(token_idx.max()) + 1
    n_heads = int(head_idx.max()) + 1

    for name, found in (
        ("layers", n_layers),
        ("tokens", n_tokens),
        ("heads", n_heads),
    ):
        want = declared.get(name)
        if want is not None and want != found:
            raise PrismValidationError(
                f"header declares {name}={want} but capture covers {found}"
            )

    missing_layers = sorted(set(range(n_layers)) - set(layer_idx.tolist()))
    if missing_layers:
        raise PrismValidationError(f"missing layers: {missing_layers}")

    expected = n_layers * n_tokens * n_heads
    if layer_idx.size != expected:
        raise PrismValidationError(
            f"incomplete capture: {layer_idx.size} records for a "
            f"{n_layers}x{n_tokens}x{n_heads} grid (expected {expected})"
        )

    # Per-token completeness and uniform head grouping.
    counts = np.zeros((n_layers, n_tokens), dtype=np.int64)
    np.add.at(counts, (layer_idx.astype(np.int64), token_idx.astype(np.int64)), 1)
    bad = np.argwhere(counts != n_heads)
    if bad.size:
        layer, token = (int(v) for v in bad[0])
        raise PrismValidationError(
            f"layer {layer} token {token} has {int(counts[layer, token])} heads, "
            f"expected {n_heads}"
        )
    # Counts are right and triples are unique, so each group is exactly 0..H-1.
    return n_layers, n_tokens, n_heads


def load_prism_archive(
    path: str,
    *,
    encoding: str | None = None,
    layout: str | None = None,
    beta_transform: str | None = None,
    limits: PrismLimits | None = None,
) -> PrismArchive:
    """Read a JSONL capture from ``path`` (UTF-8) into a :class:`PrismArchive`."""
    limits = limits or PrismLimits()
    with open(path, "rb") as handle:
        return parse_prism_archive(
            _bounded_lines(handle, limits),
            encoding=encoding,
            layout=layout,
            beta_transform=beta_transform,
            limits=limits,
        )


def _bounded_lines(handle, limits, *, length=None):
    remaining = limits.max_bytes if length is None else length
    if not 0 <= remaining <= limits.max_bytes:
        raise PrismLimitError("requested native capture slice exceeds max_bytes")
    while remaining:
        raw = handle.readline(min(remaining, limits.max_line_bytes) + 1)
        if not raw:
            if length is not None:
                raise PrismFormatError("native capture slice ends beyond EOF")
            return
        if len(raw) > remaining or len(raw) > limits.max_line_bytes:
            raise PrismLimitError("capture byte or line bound exceeded")
        try:
            yield raw.decode("utf-8")
        except UnicodeError as exc:
            raise PrismFormatError("capture is not UTF-8") from exc
        remaining -= len(raw)
    if length is None and handle.read(1):
        raise PrismLimitError("capture byte bound exceeded")


@dataclass(frozen=True)
class PrismNativeArchive:
    """One bounded native callback segment, with decoded frames per layer."""

    layer_ids: tuple[int, ...]
    head: int
    retention: np.ndarray
    beta: np.ndarray
    key: np.ndarray
    value: np.ndarray
    query: np.ndarray
    read: np.ndarray


def load_native_prism_archive(
    path, *, layer_ids, head, position_offset=0, byte_length=None, limits=None
):
    """Read the head-filtered CUDA callback JSONL, with no native runtime load.

    Supply the ordered recurrent layer IDs. Each complete repetition is one
    callback frame. Distinct prefills or replays may coexist in the file, so
    use a byte slice to isolate a run when the calling receipt has boundaries.
    The capture does not provide tokenizer positions or token IDs.
    """
    limits = limits or PrismLimits()
    layers = tuple(layer_ids)
    if (
        not layers
        or len(layers) != len(set(layers))
        or any(
            not isinstance(layer, int)
            or isinstance(layer, bool)
            or not 0 <= layer < limits.max_layers
            for layer in layers
        )
    ):
        raise PrismValidationError(
            "provide distinct bounded recurrent layer IDs in callback order"
        )
    if (
        not isinstance(head, int)
        or isinstance(head, bool)
        or not 0 <= head < limits.max_heads
    ):
        raise PrismValidationError("head is outside the declared limits")
    if not isinstance(position_offset, int) or position_offset < 0:
        raise PrismValidationError("file byte offset must be nonnegative")
    records = []
    width = None
    with open(path, "rb") as handle:
        if position_offset:
            handle.seek(position_offset - 1)
            if handle.read(1) != b"\n":
                raise PrismFormatError("native capture offset is not a record boundary")
        for lineno, line in enumerate(
            _bounded_lines(handle, limits, length=byte_length), 1
        ):
            if len(records) >= min(limits.max_records, len(layers) * limits.max_tokens):
                raise PrismLimitError("native capture record or frame cap exceeded")
            if not line.endswith("\n"):
                raise PrismFormatError("truncated native callback record")
            try:
                row = _require_mapping(json.loads(line), lineno)
            except ValueError as exc:
                raise PrismFormatError(f"line {lineno}: invalid native JSON") from exc
            match = re.fullmatch(
                r"q_conv_predelta[-_](\d+)", str(row.get("query_node"))
            )
            expected = layers[len(records) % len(layers)]
            if (
                match is None
                or int(match[1]) != expected
                or _index_field(row, "head", lineno, limits.max_heads) != head
            ):
                raise PrismValidationError(
                    f"line {lineno}: unexpected native layer order or head"
                )
            raw = row.get("raw_gates")
            if not isinstance(raw, (bool, int)) or raw not in (0, 1):
                raise PrismFormatError(f"line {lineno}: invalid raw_gates flag")
            vectors = []
            for name in ("k", "v", "q", "read"):
                if not isinstance(row.get(name), list):
                    raise PrismFormatError(f"line {lineno}: missing vector {name}")
                vector = np.asarray(row[name], dtype=np.float32)
                if width is None:
                    width = vector.size
                if (
                    not width
                    or vector.shape != (width,)
                    or not np.isfinite(vector).all()
                ):
                    raise PrismValidationError(
                        f"line {lineno}: inconsistent operand width or nonfinite vector"
                    )
                vectors.append(vector)
            scalars = []
            for gate in ("g", "beta", *(("a", "dt_bias") if raw else ())):
                value = row.get(gate)
                if not isinstance(value, list) or len(value) != 1:
                    raise PrismFormatError(
                        f"line {lineno}: expected scalar gate operand {gate}"
                    )
                scalars.append(_float_field({"operand": value[0]}, "operand", lineno))
            g, beta = scalars[:2]
            if raw:
                a, bias = scalars[2:]
                g = a * np.logaddexp(0.0, g + bias)
                beta = np.exp(-np.logaddexp(0.0, -beta))
            if not g <= 0 or not 0 <= beta <= 1:
                raise PrismValidationError(f"line {lineno}: invalid native gate")
            records.append((float(np.exp(g)), beta, *vectors))
    if not records or len(records) % len(layers):
        raise PrismValidationError("missing or incomplete native callback frame")
    arrays = []
    for column in zip(*records, strict=True):
        sample = np.asarray(column, dtype=np.float32)
        array = sample.reshape(-1, len(layers), *sample.shape[1:]).swapaxes(0, 1).copy()
        array.flags.writeable = False
        arrays.append(array)
    return PrismNativeArchive(layers, head, *arrays)
