"""Whether a round can still start after the one under way decides if a
closing session updates the RepoMemory its children would read: a round is
admitted when the searchable remainder covers the last completed round, and
the round under way has already run for the time since its snapshot."""

import time
from types import SimpleNamespace

import pytest

from kapso.execution.search_strategies.generic.strategy import GenericSearch


@pytest.mark.parametrize(
    "room_seconds, round_so_far_seconds, possible",
    [
        (None, 3600.0, True),      # no time budget
        (7200.0, 3600.0, True),    # the remainder covers a round as long as this one
        (600.0, 3600.0, False),    # it does not, and never will again
        (-30.0, 3600.0, False),    # the searchable remainder is spent
    ],
)
def test_a_further_round_needs_room_for_one_as_long_as_this(room_seconds, round_so_far_seconds, possible):
    strategy = SimpleNamespace(
        _room=lambda: room_seconds,
        budget_snapshot_monotonic=time.monotonic() - round_so_far_seconds,
    )
    assert GenericSearch._further_round_possible(strategy) is possible


def test_a_round_without_a_snapshot_is_not_judged():
    strategy = SimpleNamespace(_room=lambda: 5.0, budget_snapshot_monotonic=None)
    assert GenericSearch._further_round_possible(strategy) is True
