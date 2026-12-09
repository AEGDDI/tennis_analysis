"""Draw generation, Monte Carlo simulation and model evaluation, using stub predictors."""

import numpy as np
import pandas as pd
import pytest

from src.models.train import evaluate
from src.rg.draw import (
    _SLOTS_3_4,
    _SLOTS_5_8,
    _SLOTS_9_16,
    _SLOTS_17_32,
    create_rg_draw,
)
from src.rg.simulator import ROUNDS, RGSimulator

PLAYERS = list(range(1000, 1128))  # seeding order: 1000 is seed 1


# ---------- draw ----------

def test_draw_is_a_permutation_of_the_field():
    draw = create_rg_draw(PLAYERS, rng_seed=1)
    assert len(draw) == 128
    assert sorted(draw) == PLAYERS


def test_top_seeds_take_fixed_and_reserved_slots():
    draw = create_rg_draw(PLAYERS, rng_seed=7)
    assert draw[0] == PLAYERS[0]
    assert draw[127] == PLAYERS[1]
    assert {draw[s] for s in _SLOTS_3_4} == set(PLAYERS[2:4])
    assert {draw[s] for s in _SLOTS_5_8} == set(PLAYERS[4:8])
    assert {draw[s] for s in _SLOTS_9_16} == set(PLAYERS[8:16])
    assert {draw[s] for s in _SLOTS_17_32} == set(PLAYERS[16:32])


def test_seeds_one_and_two_are_in_opposite_halves():
    draw = create_rg_draw(PLAYERS, rng_seed=3)
    assert draw.index(PLAYERS[0]) < 64 <= draw.index(PLAYERS[1])


def test_draw_is_reproducible_with_a_seed():
    assert create_rg_draw(PLAYERS, rng_seed=5) == create_rg_draw(PLAYERS, rng_seed=5)
    assert create_rg_draw(PLAYERS, rng_seed=5) != create_rg_draw(PLAYERS, rng_seed=6)


def test_draw_rejects_wrong_field_size():
    with pytest.raises(ValueError):
        create_rg_draw(PLAYERS[:100])


# ---------- simulator ----------

class StubTracker:
    def get_player_state(self, pid, surface):
        return {"name": f"P{pid}", "rank": pid - 999, "surface_elo": 1500.0, "elo": 1500.0,
                "surf_winrate": 0.5, "form": 0.5}


class StubPredictor:
    """Lower player id always wins with probability `p_fav`."""

    def __init__(self, p_fav):
        self.p_fav = p_fav

    def predict_from_tracker(self, tracker, p1, p2, surface):
        return (self.p_fav if p1 < p2 else 1.0 - self.p_fav), {}


def test_certain_favourite_wins_every_simulation():
    sim = RGSimulator(StubPredictor(1.0), StubTracker())
    result = sim.simulate(create_rg_draw(PLAYERS, rng_seed=1), n_sim=50, verbose=False)
    top = result.iloc[0]
    assert top["player_id"] == PLAYERS[0]
    assert top["W"] == 1.0
    assert result["W"].sum() == pytest.approx(1.0)


def test_round_probabilities_are_consistent():
    sim = RGSimulator(StubPredictor(0.7), StubTracker())
    result = sim.simulate(create_rg_draw(PLAYERS, rng_seed=2), n_sim=400, seed=0, verbose=False)
    probs = result[ROUNDS].to_numpy()
    # Every player enters the draw.
    assert np.allclose(probs[:, 0], 1.0)
    # Reaching a later round is never more likely than reaching an earlier one.
    assert (np.diff(probs, axis=1) <= 1e-12).all()
    # Exactly 128 / 2^r players are still in after round r in every simulation.
    for r, col in enumerate(ROUNDS):
        assert result[col].sum() == pytest.approx(128 / 2**r)


def test_simulation_is_reproducible_with_a_seed():
    draw = create_rg_draw(PLAYERS, rng_seed=4)
    a = RGSimulator(StubPredictor(0.6), StubTracker()).simulate(draw, n_sim=200, seed=9, verbose=False)
    b = RGSimulator(StubPredictor(0.6), StubTracker()).simulate(draw, n_sim=200, seed=9, verbose=False)
    pd.testing.assert_frame_equal(a, b)


def test_match_probabilities_are_cached_symmetrically():
    sim = RGSimulator(StubPredictor(0.8), StubTracker())
    assert sim._match_prob(1000, 1001) == pytest.approx(0.8)
    assert sim._prob_cache[(1001, 1000)] == pytest.approx(0.2)


def test_simulator_rejects_wrong_draw_size():
    sim = RGSimulator(StubPredictor(0.5), StubTracker())
    with pytest.raises(ValueError):
        sim.simulate(PLAYERS[:64], n_sim=1, verbose=False)


# ---------- evaluation metrics ----------

class FixedModel:
    """Predicts the same probability for every row."""

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def test_evaluate_reports_standard_metrics():
    from src.features.builder import MODEL_FEATURES

    df = pd.DataFrame({c: [0.0, 0.0] for c in MODEL_FEATURES})
    df["target"] = [1, 0]
    metrics = evaluate(FixedModel(0.5), df)
    assert metrics["n"] == 2
    assert metrics["brier_score"] == pytest.approx(0.25)
    assert metrics["log_loss"] == pytest.approx(np.log(2))
