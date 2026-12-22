"""Shared fixtures."""

import math

import pytest

from enex_analysis import dynamic_context


@pytest.fixture
def whole_step_pieces(monkeypatch):
    """Solve every interval between two schedule changes at once, whatever its length.

    One long backward-Euler solve can be checked by hand.  Runs limit a piece to
    ``MAX_PIECE_S``; ``test_tank_piece_width.py`` tests that limit.
    """
    monkeypatch.setattr(dynamic_context, "MAX_PIECE_S", math.inf)
