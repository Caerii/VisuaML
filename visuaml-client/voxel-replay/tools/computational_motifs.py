"""Typed executable motifs for batches of event sequences.

Inputs are integer arrays shaped (examples, events, 3): key, value, predicate.
A query contains a key and an access position. Motifs return one integer per row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class EventBatch:
    events: np.ndarray
    query: np.ndarray

    def __post_init__(self):
        if (
            self.events.ndim != 3
            or self.events.shape[2] != 3
            or not len(self.events)
            or not self.events.shape[1]
            or self.query.shape != (len(self.events), 2)
            or self.events.dtype.kind not in "iu"
            or self.query.dtype.kind not in "iu"
        ):
            raise ValueError(
                "expected integer events [batch, steps, 3] and queries [batch, 2]"
            )

    def take(self, indices) -> EventBatch:
        return EventBatch(self.events[indices], self.query[indices])


@dataclass(frozen=True)
class Motif:
    name: str
    reduction: Literal["first", "last", "sum", "count", "min", "max", "stack", "queue"]
    window: int | None = None
    conditional: bool = False
    relation: bool = False

    def __post_init__(self):
        if self.reduction not in (
            "first",
            "last",
            "sum",
            "count",
            "min",
            "max",
            "stack",
            "queue",
        ):
            raise ValueError(f"unknown reduction: {self.reduction}")
        if self.window is not None and self.window <= 0:
            raise ValueError("window must be positive")

    def apply(self, batch: EventBatch) -> np.ndarray:
        keys, values, flags = batch.events.transpose(2, 0, 1)
        positions = np.arange(keys.shape[1])
        key, access = batch.query.T
        if self.relation:
            key = (key + 1) % 4
        selected = keys == key[:, None]
        if self.window:
            selected &= positions >= len(positions) - self.window
        if self.conditional:
            selected &= flags != 0
        if self.reduction == "count":
            return selected.sum(1) % 8
        if self.reduction == "sum":
            return np.where(selected, values, 0).sum(1) % 8
        if self.reduction == "min":
            result = np.where(selected, values, 8).min(1)
            return np.where(result == 8, 0, result)
        if self.reduction == "max":
            return np.where(selected, values, 0).max(1)
        if self.reduction in ("stack", "queue"):
            order = (
                selected.cumsum(1)
                if self.reduction == "queue"
                else selected[:, ::-1].cumsum(1)[:, ::-1]
            )
            return np.where(selected & (order == access[:, None] + 1), values, 0).sum(1)
        order = selected if self.reduction == "first" else selected[:, ::-1]
        index = order.argmax(1)
        if self.reduction == "last":
            index = keys.shape[1] - 1 - index
        return np.where(selected.any(1), values[np.arange(len(values)), index], 0)


BASE = MappingProxyType(
    {
        **{
            k: Motif(k, k)
            for k in ("first", "last", "count", "sum", "min", "max", "stack", "queue")
        },
        "conditional_last": Motif("conditional_last", "last", conditional=True),
        "recent_last": Motif("recent_last", "last", window=3),
        "related_first": Motif("related_first", "first", relation=True),
    }
)

COMPOSITIONS = MappingProxyType(
    {
        f"conditional_{op}": Motif(f"conditional_{op}", op, conditional=True)
        for op in ("sum", "max", "count")
    }
    | {
        f"recent_{op}": Motif(f"recent_{op}", op, window=3)
        for op in ("sum", "max", "count")
    }
)


@dataclass(frozen=True)
class Decision:
    status: str
    motif: str | None
    contenders: tuple[str, ...]
    accuracy: float


def predictions(catalogue, batch):
    return {name: motif.apply(batch) for name, motif in catalogue.items()}


def identify(outputs, labels, minimum=0.85, margin=0.10):
    """Separate contradictory evidence, ambiguity, and an empty catalogue."""
    if (
        labels.ndim != 1
        or not len(labels)
        or not all(v.shape == labels.shape for v in outputs.values())
    ):
        raise ValueError(
            "candidate predictions and labels must be aligned nonempty vectors"
        )
    if not outputs:
        return Decision("empty", None, (), 0.0)
    grades = {name: float(np.mean(y == labels)) for name, y in outputs.items()}
    best = max(grades.values())
    contenders = tuple(name for name, value in grades.items() if best - value < margin)
    if best < minimum:
        return Decision("unexplained", None, contenders, best)
    if len(contenders) != 1:
        return Decision("ambiguous", None, contenders, best)
    return Decision("matched", contenders[0], contenders, best)


def diagnostic_order(outputs, size, limit):
    """Greedily cover unresolved pairs using only candidate predictions."""
    labels = list(outputs.values())
    if len(labels) < 2:
        return np.arange(min(size, limit))
    diff = np.stack(
        [a != b for i, a in enumerate(labels) for b in labels[i + 1 :]], axis=1
    )
    pending = np.ones(diff.shape[1], dtype=bool)
    available = np.ones(size, dtype=bool)
    positions = []
    for _ in range(min(limit, size)):
        scores = np.where(available, diff[:, pending].sum(1), -1)
        if scores.max() == 0:
            pending[:] = True
            scores = np.where(available, diff.sum(1), -1)
        index = int(scores.argmax())
        available[index] = False
        pending &= ~diff[index]
        positions.append(index)
    return np.asarray(positions)
