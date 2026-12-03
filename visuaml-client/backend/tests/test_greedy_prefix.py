import pytest

from visuaml.fast_weights.greedy_prefix import verify_greedy_prefix


def test_accepted_cursor_resumes_after_last_checked_decision():
    calls = []

    def advance(cursor, token):
        calls.append((cursor, token))
        return cursor + 1

    result = verify_greedy_prefix(0, (5, 6, 7), winner=lambda at: 5 + at, advance=advance)
    assert result.accepted and result.cursor == 2 and result.tokens == (5, 6, 7)
    assert calls == [(0, 5), (1, 6)]
    assert advance(result.cursor, result.tokens[-1]) == 3


def test_rejected_prefix_does_not_continue_after_mismatch():
    fed = []

    def advance(cursor, token):
        fed.append(token)
        return cursor + 1

    result = verify_greedy_prefix(0, (3, 9, 5), winner=lambda at: at + 3, advance=advance)
    assert not result.accepted and result.first_mismatch == 1
    assert result.tokens == (3,) and result.cursor is None and fed == [3]
    with pytest.raises(ValueError, match="at least one"):
        verify_greedy_prefix(0, (), winner=int, advance=advance)
