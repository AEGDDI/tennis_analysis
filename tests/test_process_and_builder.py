"""Data cleaning and the symmetrised modelling table."""

import numpy as np
import pandas as pd
import pytest

from src.data.process import clean_matches
from src.features.builder import MODEL_FEATURES, symmetrize


def raw_rows():
    """Two raw Sackmann-style rows, deliberately out of order and partly missing."""
    return pd.DataFrame(
        [
            {
                "tourney_date": 20240108, "tourney_id": "T2", "round": "F",
                "winner_id": 1.0, "loser_id": 2.0, "surface": "Clay",
                "tourney_level": "G", "score": "6-4 6-4",
                "winner_rank": 1, "loser_rank": None,
                "winner_rank_points": 9000, "loser_rank_points": None,
                "winner_age": 25.0, "loser_age": 30.0,
            },
            {
                "tourney_date": 20240101, "tourney_id": "T1", "round": "R32",
                "winner_id": 2.0, "loser_id": 3.0, "surface": "Indoor",
                "tourney_level": "X", "score": "6-1 RET",
                "winner_rank": 50, "loser_rank": 70,
                "winner_rank_points": 800, "loser_rank_points": 500,
                "winner_age": 30.0, "loser_age": 22.0,
            },
        ]
    )


def test_clean_matches_sorts_and_indexes():
    out = clean_matches(raw_rows())
    assert list(out["tourney_id"]) == ["T1", "T2"]
    assert list(out["match_idx"]) == [0, 1]
    assert pd.api.types.is_datetime64_any_dtype(out["tourney_date"])


def test_clean_matches_flags_incomplete_and_fills():
    out = clean_matches(raw_rows()).set_index("tourney_id")
    assert out.loc["T1", "is_complete"] == False  # noqa: E712 (retirement)
    assert out.loc["T2", "is_complete"] == True  # noqa: E712
    assert out.loc["T2", "loser_rank"] == 9999
    assert out.loc["T2", "loser_rank_points"] == 0.0
    assert out.loc["T1", "surface"] == "Unknown"
    assert out.loc["T1", "tourney_level_label"] == "Other"
    assert out["winner_id"].dtype.kind == "i"


def feature_row(**overrides):
    row = {
        "winner_id": 1, "loser_id": 2, "winner_name": "A", "loser_name": "B",
        "winner_elo": 1600.0, "loser_elo": 1500.0,
        "winner_surface_elo": 1550.0, "loser_surface_elo": 1450.0,
        "winner_rank": 5, "loser_rank": 40,
        "winner_rank_points": 5000.0, "loser_rank_points": 1000.0,
        "winner_surf_winrate": 0.7, "loser_surf_winrate": np.nan,
        "winner_form": 0.8, "loser_form": 0.4,
        "winner_h2h_winrate": 0.75, "h2h_total": 4,
        "winner_surf_n": 10, "loser_surf_n": 0,
        "age_diff_raw": -3.0,
        "tourney_date": pd.Timestamp("2024-01-01"), "year": 2024, "surface": "Clay",
        "match_idx": 0, "is_complete": True,
    }
    row.update(overrides)
    return row


def test_symmetrize_doubles_rows_with_both_targets():
    out = symmetrize(pd.DataFrame([feature_row()]))
    assert len(out) == 2
    assert sorted(out["target"]) == [0, 1]
    assert set(MODEL_FEATURES) <= set(out.columns)


def test_symmetrize_features_are_antisymmetric():
    out = symmetrize(pd.DataFrame([feature_row()]))
    win, lose = out[out["target"] == 1].iloc[0], out[out["target"] == 0].iloc[0]
    for col in ["elo_diff", "surface_elo_diff", "rank_diff", "rank_points_diff",
                "surf_winrate_diff", "form_diff", "age_diff"]:
        assert win[col] == pytest.approx(-lose[col]), col
    assert win["p1_h2h_winrate"] + lose["p1_h2h_winrate"] == pytest.approx(1.0)
    assert win["h2h_total"] == lose["h2h_total"]


def test_symmetrize_fills_missing_rates_with_half():
    out = symmetrize(pd.DataFrame([feature_row()]))
    win = out[out["target"] == 1].iloc[0]
    assert win["p2_surf_winrate"] == 0.5
    assert win["surf_winrate_diff"] == pytest.approx(0.7 - 0.5)
