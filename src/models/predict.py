"""Live match prediction and tournament simulation."""

import difflib
from collections import defaultdict, deque
from functools import partial
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
import xgboost as xgb

from ..features.elo import DEFAULT_ELO, update_elo
from ..features.builder import MODEL_FEATURES

DEFAULT_MODEL_PATH = "models/xgb_atp.joblib"


def _h2h_factory():
    return [0, 0]


class PlayerStateTracker:
    """
    Replays all historical matches chronologically and maintains
    the current live state for every player.
    """

    def __init__(self, form_window: int = 20, surface_window_days: int = 365):
        self.form_window = form_window
        self.surface_window = pd.Timedelta(days=surface_window_days)

        self.global_elo: Dict[int, float] = {}
        self.surface_elo: Dict[Tuple[int, str], float] = {}
        self.rank: Dict[int, int] = {}
        self.rank_points: Dict[int, float] = {}
        self.age: Dict[int, float] = {}
        self.name: Dict[int, str] = {}
        self.last_match: Dict[int, pd.Timestamp] = {}

        self.form_dq: Dict[int, deque] = defaultdict(partial(deque, maxlen=form_window))
        self.surf_dq: Dict[Tuple, deque] = defaultdict(deque)
        self.h2h: Dict[Tuple[int, int], list] = defaultdict(_h2h_factory)

        self._last_date: Optional[pd.Timestamp] = None

    def _surf_stats(self, player_id: int, surface: str, date: pd.Timestamp):
        key = (player_id, surface)
        cutoff = date - self.surface_window
        dq = self.surf_dq[key]
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        n = len(dq)
        wr = sum(r for _, r in dq) / n if n > 0 else np.nan
        return wr, n

    def process_match(self, row) -> None:
        wid, lid = int(row.winner_id), int(row.loser_id)
        surface = row.surface
        date = row.tourney_date

        wg = self.global_elo.get(wid, DEFAULT_ELO)
        lg = self.global_elo.get(lid, DEFAULT_ELO)
        ws = self.surface_elo.get((wid, surface), DEFAULT_ELO)
        ls = self.surface_elo.get((lid, surface), DEFAULT_ELO)
        self.global_elo[wid], self.global_elo[lid] = update_elo(wg, lg)
        self.surface_elo[(wid, surface)], self.surface_elo[(lid, surface)] = update_elo(ws, ls)

        self.form_dq[wid].append(1)
        self.form_dq[lid].append(0)

        self.surf_dq[(wid, surface)].append((date, 1))
        self.surf_dq[(lid, surface)].append((date, 0))

        key = (min(wid, lid), max(wid, lid))
        if wid == key[0]:
            self.h2h[key][0] += 1
        else:
            self.h2h[key][1] += 1

        self.rank[wid] = int(row.winner_rank)
        self.rank[lid] = int(row.loser_rank)
        self.rank_points[wid] = float(row.winner_rank_points)
        self.rank_points[lid] = float(row.loser_rank_points)
        if not np.isnan(float(row.winner_age or np.nan)):
            self.age[wid] = float(row.winner_age)
        if not np.isnan(float(row.loser_age or np.nan)):
            self.age[lid] = float(row.loser_age)
        if hasattr(row, "winner_name"):
            self.name[wid] = str(row.winner_name)
        if hasattr(row, "loser_name"):
            self.name[lid] = str(row.loser_name)

        self.last_match[wid] = date
        self.last_match[lid] = date
        self._last_date = date

    def process_all(self, matches: pd.DataFrame) -> None:
        for row in tqdm(matches.itertuples(index=False), total=len(matches), desc="Building state"):
            self.process_match(row)

    def get_player_state(self, player_id: int, surface: str) -> dict:
        date = self._last_date or pd.Timestamp.now()
        wr, sn = self._surf_stats(player_id, surface, date)
        fdq = self.form_dq[player_id]
        fn = len(fdq)
        return {
            "id": player_id,
            "name": self.name.get(player_id, str(player_id)),
            "elo": self.global_elo.get(player_id, DEFAULT_ELO),
            "surface_elo": self.surface_elo.get((player_id, surface), DEFAULT_ELO),
            "rank": self.rank.get(player_id, 9999),
            "rank_points": self.rank_points.get(player_id, 0.0),
            "surf_winrate": wr if not np.isnan(wr) else 0.5,
            "surf_n": sn,
            "form": sum(fdq) / fn if fn > 0 else 0.5,
            "form_n": fn,
            "age": self.age.get(player_id, 26.0),
        }

    def get_h2h(self, p1_id: int, p2_id: int) -> Tuple[int, int, float]:
        key = (min(p1_id, p2_id), max(p1_id, p2_id))
        wins_min, wins_max = self.h2h[key]
        if p1_id == key[0]:
            p1w, p2w = wins_min, wins_max
        else:
            p1w, p2w = wins_max, wins_min
        total = p1w + p2w
        winrate = p1w / total if total > 0 else 0.5
        return p1w, p2w, winrate

    def find_player_id(self, name: str, cutoff: float = 0.6) -> Optional[int]:
        names = list(self.name.values())
        ids = list(self.name.keys())
        matches = difflib.get_close_matches(name, names, n=1, cutoff=cutoff)
        if not matches:
            return None
        return ids[names.index(matches[0])]

    def search_players(self, query: str, n: int = 10) -> List[Tuple[int, str]]:
        q = query.lower()
        return [(pid, nm) for pid, nm in self.name.items() if q in nm.lower()][:n]


class MatchPredictor:
    """Wraps a trained XGBoost model to predict single match outcomes."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model: xgb.XGBClassifier = joblib.load(model_path)

    def predict(
        self,
        p1: dict,
        p2: dict,
        surface: str,
        h2h_winrate: float = 0.5,
        h2h_total: int = 0,
    ) -> float:
        """Return win probability for p1 against p2."""
        feat = {
            "elo_diff": p1["elo"] - p2["elo"],
            "surface_elo_diff": p1["surface_elo"] - p2["surface_elo"],
            "rank_diff": p1["rank"] - p2["rank"],
            "rank_points_diff": p1["rank_points"] - p2["rank_points"],
            "p1_h2h_winrate": h2h_winrate,
            "h2h_total": h2h_total,
            "surf_winrate_diff": p1["surf_winrate"] - p2["surf_winrate"],
            "form_diff": p1["form"] - p2["form"],
            "age_diff": p1["age"] - p2["age"],
            "p1_surf_n": p1["surf_n"],
            "p2_surf_n": p2["surf_n"],
        }
        X = pd.DataFrame([feat])[MODEL_FEATURES]
        return float(self.model.predict_proba(X)[0, 1])

    def predict_from_tracker(
        self,
        tracker: PlayerStateTracker,
        p1_id: int,
        p2_id: int,
        surface: str,
    ) -> Tuple[float, dict]:
        """Convenience method using live state from a PlayerStateTracker."""
        s1 = tracker.get_player_state(p1_id, surface)
        s2 = tracker.get_player_state(p2_id, surface)
        _, _, h2h_wr = tracker.get_h2h(p1_id, p2_id)
        h2h_total = sum(tracker.h2h.get((min(p1_id, p2_id), max(p1_id, p2_id)), [0, 0]))
        prob = self.predict(s1, s2, surface, h2h_wr, h2h_total)
        return prob, {"p1": s1, "p2": s2, "h2h_winrate": h2h_wr, "h2h_total": h2h_total}
