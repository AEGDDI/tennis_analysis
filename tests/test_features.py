"""Head-to-head, recent form and surface win-rate features: values and absence of look-ahead."""

import numpy as np
import pytest

from src.features.form import compute_recent_form
from src.features.h2h import compute_h2h
from src.features.surface import compute_surface_winrates
from tests.conftest import make_matches


# ---------- head-to-head ----------

def test_h2h_uses_only_previous_matches(three_matches):
    out = compute_h2h(three_matches)
    assert list(out["winner_h2h_wins"]) == [0, 1, 0]
    assert list(out["winner_h2h_losses"]) == [0, 0, 2]
    assert list(out["h2h_total"]) == [0, 1, 2]


def test_h2h_winrate_defaults_to_half_without_history(three_matches):
    out = compute_h2h(three_matches)
    assert out.loc[0, "winner_h2h_winrate"] == 0.5
    assert out.loc[1, "winner_h2h_winrate"] == 1.0
    assert out.loc[2, "winner_h2h_winrate"] == 0.0


def test_h2h_does_not_depend_on_id_order():
    a = compute_h2h(make_matches([("2024-01-01", 10, 3, "Clay"), ("2024-01-02", 10, 3, "Clay")]))
    b = compute_h2h(make_matches([("2024-01-01", 3, 10, "Clay"), ("2024-01-02", 3, 10, "Clay")]))
    assert list(a["winner_h2h_wins"]) == list(b["winner_h2h_wins"]) == [0, 1]


# ---------- recent form ----------

def test_form_is_nan_before_first_match(three_matches):
    out = compute_recent_form(three_matches)
    assert np.isnan(out.loc[0, "winner_form"])
    assert np.isnan(out.loc[0, "loser_form"])
    assert out.loc[0, "form_diff"] == 0.0  # NaN filled with 0.5 on both sides


def test_form_counts_previous_results(three_matches):
    out = compute_recent_form(three_matches)
    # Before match 3, player 2 has lost twice and player 1 has won twice.
    assert out.loc[2, "winner_form"] == 0.0
    assert out.loc[2, "loser_form"] == 1.0
    assert out.loc[2, "winner_form_n"] == 2


def test_form_window_keeps_only_last_n():
    matches = make_matches(
        [("2024-01-01", 1, 2, "Clay"), ("2024-01-02", 2, 1, "Clay"), ("2024-01-03", 1, 2, "Clay")]
    )
    out = compute_recent_form(matches, window=1)
    # With a window of 1, player 1's form before match 3 is only the loss in match 2.
    assert out.loc[2, "winner_form"] == 0.0
    assert out.loc[2, "winner_form_n"] == 1


# ---------- surface win rate ----------

def test_surface_winrate_is_per_surface(three_matches):
    out = compute_surface_winrates(three_matches)
    # Match 3 is the first hard-court match: no hard-court history yet.
    assert np.isnan(out.loc[2, "winner_surf_winrate"])
    assert out.loc[2, "winner_surf_n"] == 0
    # Match 2 sees one clay result for each player.
    assert out.loc[1, "winner_surf_winrate"] == 1.0
    assert out.loc[1, "loser_surf_winrate"] == 0.0


def test_surface_winrate_drops_results_outside_window():
    matches = make_matches(
        [("2023-01-01", 1, 2, "Clay"), ("2024-06-01", 2, 1, "Clay")]
    )
    out = compute_surface_winrates(matches, window_days=365)
    # The 2023 match is more than 365 days earlier, so it no longer counts.
    assert out.loc[1, "winner_surf_n"] == 0
    assert np.isnan(out.loc[1, "winner_surf_winrate"])
    assert out.loc[1, "surf_winrate_diff"] == pytest.approx(0.0)
