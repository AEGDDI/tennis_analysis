"""Shared fixtures: small, hand-built match tables so every test runs offline in milliseconds."""

import pandas as pd
import pytest


def make_matches(rows):
    """Build a match table from (date, winner_id, loser_id, surface) tuples, in the given order."""
    return pd.DataFrame(
        [
            {
                "tourney_date": pd.Timestamp(date),
                "winner_id": w,
                "loser_id": l,
                "surface": surface,
            }
            for date, w, l, surface in rows
        ]
    )


@pytest.fixture
def three_matches():
    """Player 1 beats 2 twice on clay, then 2 beats 1 on hard."""
    return make_matches(
        [
            ("2024-01-01", 1, 2, "Clay"),
            ("2024-01-08", 1, 2, "Clay"),
            ("2024-01-15", 2, 1, "Hard"),
        ]
    )
