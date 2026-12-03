"""Verify an actual greedy prefix and keep the accepted decoder cursor."""

from dataclasses import dataclass
from typing import Callable, Generic, Iterable, TypeVar


State = TypeVar("State")


@dataclass(frozen=True, slots=True)
class GreedyPrefixCheck(Generic[State]):
    tokens: tuple[int, ...]
    first_mismatch: int | None
    cursor: State | None

    @property
    def accepted(self):
        return self.first_mismatch is None


def verify_greedy_prefix(initial: State, expected: Iterable[int], *,
                         winner: Callable[[State], int],
                         advance: Callable[[State, int], State]) -> GreedyPrefixCheck[State]:
    """Check greedy choices without feeding a token the decoder did not choose.

    On success, the cursor still contains the logits that produced the last
    verified token. Feed that token once to continue the accepted trajectory.
    """
    expected = tuple(expected)
    if not expected:
        raise ValueError("The verified prefix must contain at least one token.")
    cursor = initial
    for i, token in enumerate(expected):
        if winner(cursor) != token:
            return GreedyPrefixCheck(expected[:i], i, None)
        if i + 1 < len(expected):
            cursor = advance(cursor, token)
    return GreedyPrefixCheck(expected, None, cursor)
