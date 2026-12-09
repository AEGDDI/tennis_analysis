import pytest

from src.features.elo import (
    DEFAULT_ELO,
    K,
    compute_elo_ratings,
    get_current_elo,
    update_elo,
    win_prob,
)


def test_win_prob_equal_ratings_is_half():
    assert win_prob(1500, 1500) == pytest.approx(0.5)


def test_win_prob_is_complementary():
    assert win_prob(1700, 1500) + win_prob(1500, 1700) == pytest.approx(1.0)


def test_win_prob_400_point_gap_is_ten_to_one():
    assert win_prob(1900, 1500) == pytest.approx(10 / 11)


def test_update_elo_is_zero_sum():
    new_w, new_l = update_elo(1600, 1500)
    assert (new_w - 1600) + (new_l - 1500) == pytest.approx(0.0)


def test_update_elo_equal_ratings_moves_half_k():
    new_w, new_l = update_elo(1500, 1500)
    assert new_w == pytest.approx(1500 + K / 2)
    assert new_l == pytest.approx(1500 - K / 2)


def test_compute_elo_records_ratings_before_each_match(three_matches):
    out = compute_elo_ratings(three_matches)
    # First match: nobody has played, so both start at the default.
    assert out.loc[0, "winner_elo"] == DEFAULT_ELO
    assert out.loc[0, "loser_elo"] == DEFAULT_ELO
    # Second match uses the ratings after the first match, not after the second.
    expected_w, expected_l = update_elo(DEFAULT_ELO, DEFAULT_ELO)
    assert out.loc[1, "winner_elo"] == pytest.approx(expected_w)
    assert out.loc[1, "loser_elo"] == pytest.approx(expected_l)


def test_surface_elo_is_tracked_separately(three_matches):
    out = compute_elo_ratings(three_matches)
    # Third match is the first on hard court: surface Elo starts fresh,
    # while global Elo carries the two clay results.
    assert out.loc[2, "winner_surface_elo"] == DEFAULT_ELO
    assert out.loc[2, "loser_surface_elo"] == DEFAULT_ELO
    assert out.loc[2, "winner_elo"] < DEFAULT_ELO  # player 2 lost twice before
    assert out.loc[2, "loser_elo"] > DEFAULT_ELO


def test_diff_columns_are_winner_minus_loser(three_matches):
    out = compute_elo_ratings(three_matches)
    assert (out["elo_diff"] == out["winner_elo"] - out["loser_elo"]).all()
    assert (out["surface_elo_diff"] == out["winner_surface_elo"] - out["loser_surface_elo"]).all()


def test_get_current_elo_matches_replay(three_matches):
    global_elo, surf_elo = get_current_elo(three_matches)
    # Replay by hand.
    g1, g2 = update_elo(DEFAULT_ELO, DEFAULT_ELO)
    g1, g2 = update_elo(g1, g2)
    g2, g1 = update_elo(g2, g1)
    assert global_elo[1] == pytest.approx(g1)
    assert global_elo[2] == pytest.approx(g2)
    assert set(surf_elo) == {(1, "Clay"), (2, "Clay"), (1, "Hard"), (2, "Hard")}
    assert sum(global_elo.values()) == pytest.approx(2 * DEFAULT_ELO)
