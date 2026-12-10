# 4_simulate_rg2026.py
# Builds the official Roland Garros 2026 draw (seeds confirmed May 21 2026),
# runs 20 000 Monte Carlo simulations, and saves results for the Streamlit app.
# Output: data/rg2026_results.pkl

import os
import pickle

import pandas as pd

from src.models.predict import MatchPredictor, PlayerStateTracker
from src.rg.clay_rating import compute_clay_ratings
from src.rg.draw import create_rg_draw
from src.rg.simulator import RGSimulator

DRAW_SIZE = 128
N_SIM     = 20_000
SEED      = 42

# Official RG 2026 seedings 1-32 (ATP rankings, Alcaraz withdrawn)
# Source: ATP / Roland Garros official draw, announced 21 May 2026
OFFICIAL_SEEDS = [
    "Jannik Sinner",              # 1
    "Alexander Zverev",           # 2
    "Novak Djokovic",             # 3
    "Felix Auger-Aliassime",      # 4
    "Ben Shelton",                # 5
    "Alex De Minaur",             # 6
    "Taylor Fritz",               # 7
    "Daniil Medvedev",            # 8
    "Alexander Bublik",           # 9
    "Casper Ruud",                # 10
    "Jiri Lehecka",               # 11
    "Karen Khachanov",            # 12
    "Andrey Rublev",              # 13
    "Flavio Cobolli",             # 14
    "Valentin Vacherot",          # 15
    "Tommy Paul",                 # 16
    "Francisco Cerundolo",        # 17
    "Frances Tiafoe",             # 18
    "Luciano Darderi",            # 19
    "Learner Tien",               # 20
    "Alejandro Davidovich Fokina",# 21
    "Cameron Norrie",             # 22
    "Jakub Mensik",               # 23
    "Arthur Rinderknech",         # 24
    "Tomas Martin Etcheverry",    # 25
    "Arthur Fils",                # 26
    "Corentin Moutet",            # 27
    "Tallon Griekspoor",          # 28
    "Brandon Nakashima",          # 29
    "Ugo Humbert",                # 30
    "Joao Fonseca",               # 31
    "Alex Michelsen",             # 32
]

EXCLUDED_NAMES = {"alcaraz"}


def resolve_seeds(tracker: PlayerStateTracker) -> list[int]:
    """Map the 32 official seed names to player IDs via the tracker."""
    seeded_ids = []
    for i, name in enumerate(OFFICIAL_SEEDS, start=1):
        pid = tracker.find_player_id(name, cutoff=0.6)
        if pid is None:
            print(f"  WARNING: seed {i} '{name}' not found in tracker — skipping")
        else:
            found_name = tracker.name.get(pid, str(pid))
            print(f"  Seed {i:2d}: {name:<30} -> {found_name} (id {pid})")
            seeded_ids.append(pid)
    return seeded_ids


if __name__ == "__main__":
    print("Loading model and player states...")
    predictor = MatchPredictor(model_path="models/xgb_atp.joblib")

    with open("data/processed/player_states.pkl", "rb") as f:
        tracker: PlayerStateTracker = pickle.load(f)

    print(f"  {len(tracker.name):,} players loaded")

    # ── 1. Resolve official seeds ─────────────────────────────────────────────
    print("\nResolving official RG 2026 seeds...")
    seeded_ids = resolve_seeds(tracker)
    seeded_set = set(seeded_ids)
    print(f"  {len(seeded_ids)}/32 seeds resolved")

    # ── 2. Fill remaining 96 slots with ranked unseeded players ───────────────
    cutoff = tracker._last_date - pd.DateOffset(months=6)

    ranked_unseeded = sorted(
        [
            pid for pid, r in tracker.rank.items()
            if r < 9999
            and pid not in seeded_set
            and tracker.last_match.get(pid, pd.Timestamp.min) >= cutoff
            and not any(exc in tracker.name.get(pid, "").lower() for exc in EXCLUDED_NAMES)
        ],
        key=lambda pid: tracker.rank[pid],
    )[: DRAW_SIZE - len(seeded_ids)]

    player_ids_128 = seeded_ids + ranked_unseeded
    print(f"  Draw: {len(seeded_ids)} seeds + {len(ranked_unseeded)} unseeded = {len(player_ids_128)} total")

    if len(player_ids_128) != DRAW_SIZE:
        raise RuntimeError(f"Expected {DRAW_SIZE} players, got {len(player_ids_128)}")

    # ── 3. Compute clay ratings (for app display only, not for seeding) ────────
    print("\nComputing clay strength scores (for display)...")
    ratings = compute_clay_ratings(tracker, player_ids_128)

    # ── 4. Create draw and simulate ───────────────────────────────────────────
    print("\nCreating draw (official Grand Slam seeding rules)...")
    draw = create_rg_draw(player_ids_128, rng_seed=SEED)

    print(f"\nRunning {N_SIM:,} Monte Carlo simulations...")
    simulator = RGSimulator(predictor, tracker)
    results = simulator.simulate(draw, n_sim=N_SIM, seed=SEED, verbose=True)

    os.makedirs("data", exist_ok=True)
    with open("data/rg2026_results.pkl", "wb") as f:
        pickle.dump({"results": results, "ratings": ratings, "draw": draw}, f)

    print("\n=== Top 10 Championship Odds ===")
    for _, row in results.head(10).iterrows():
        print(f"  {row['name']:<25}  {row['W']:.1%}")

    print("\nDone — results saved to data/rg2026_results.pkl")
