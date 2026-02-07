from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# -- user config --

RATINGS_CSV = "Data/DWTS_ratings.csv"
OUT_JSON = "Results/vote_model_params.json"

FINALE_WEEK_CUT = 9
RANDOM_SEED = 0

# -- anchors --

ANCHOR_EPISODES: List[Tuple[int, int, float]] = [
    (34, 11, 72e6),
    (33, 2, 14e6),
    (33, 9, 33e6),
    (34, 9, 55.4e6),
    (34, 10, 55.9e6),
]

SEASON_TOTAL_ANCHORS: List[Tuple[int, float]] = [
    (34, 500e6),
]

# -- data helpers --

# returns viewership info as a long df

def load_viewership_long() -> pd.DataFrame:
    df = pd.read_csv(RATINGS_CSV)

    df["season"] = (
        df["season_key"].astype(str)
        .str.replace("season", "", regex=False)
        .astype(int)
    )

    week_cols = [c for c in df.columns if c.startswith("week")]

    # converts row-season, column-week form to season-week form

    long = df.melt(
        id_vars=["season"],
        value_vars=week_cols,
        var_name="week",
        value_name="viewers_millions",
    )

    long["week"] = long["week"].str.replace("week", "").astype(int)
    long["viewers_millions"] = pd.to_numeric(long["viewers_millions"], errors="coerce")
    long = long.dropna()

    return long.sort_values(["season", "week"]).reset_index(drop=True)


def build_viewer_lookup(df: pd.DataFrame) -> Dict[Tuple[int, int], float]:
    return {
        (int(r.season), int(r.week)): float(r.viewers_millions)
        for r in df.itertuples(index=False)
    }

# -- model --

@dataclass(frozen=True)
class VoteModelConfig:
    s0: int = 1
    finale_week_cut: int = FINALE_WEEK_CUT
    floor_base: float = 4e6
    floor_slope: float = 0.15e6
    cap_old: float = 14e6
    cap_season_max: int = 32

    lam_cap: float = 50.0
    lam_season_total: float = 1e-14
    lam_reg: float = 1e-2

    shock_seasons: Tuple[int, ...] = (33, 34)

# calculates vote floor

def votes_floor(season: int, cfg: VoteModelConfig) -> float:
    return cfg.floor_base + cfg.floor_slope * (season - 1)

# stores a dict of params passed through for grid-testing

def unpack_params(x: np.ndarray, cfg: VoteModelConfig) -> Dict[str, float]:
    p = {
        "alpha": x[0],
        "beta_s": x[1],
        "beta_w": x[2],
        "delta_late": x[3],
    }
    for i, s in enumerate(cfg.shock_seasons):
        p[f"gamma_{s}"] = x[4 + i]
    return p

# computes R(s,t)

def log_rate(season: int, week: int, p: Dict[str, float], cfg: VoteModelConfig) -> float:
    fs = season - cfg.s0
    fw = np.log(max(1, week))
    late = 1.0 if week >= cfg.finale_week_cut else 0.0
    gamma = p.get(f"gamma_{season}", 0.0)
    return p["alpha"] + p["beta_s"] * fs + p["beta_w"] * fw + p["delta_late"] * late + gamma

# computes TV-hat based on R(s,t) and viewership

def total_votes(viewers_m: float, season: int, week: int, p, cfg) -> float:
    raw = viewers_m * 1e6 * np.exp(log_rate(season, week, p, cfg))
    return max(raw, votes_floor(season, cfg))

# -- loss function --

def loss_fn(x, cfg, viewer, anchors, season_totals):
    p = unpack_params(x, cfg)
    loss = 0.0

    # episode anchors
    for s, w, v in anchors:
        if (s, w) not in viewer:
            continue
        pred = total_votes(viewer[(s, w)], s, w, p, cfg)
        loss += (np.log(pred) - np.log(v)) ** 2

    # season total anchors
    for s, v_tot in season_totals:
        weeks = [w for (ss, w) in viewer if ss == s]
        pred_tot = sum(
            total_votes(viewer[(s, w)], s, w, p, cfg) for w in weeks
        )
        loss += cfg.lam_season_total * (pred_tot - v_tot) ** 2

    # cap penalty
    for (s, w), vm in viewer.items():
        if s <= cfg.cap_season_max:
            v = total_votes(vm, s, w, p, cfg)
            if v > cfg.cap_old:
                loss += cfg.lam_cap * ((v - cfg.cap_old) / cfg.cap_old) ** 2

    # regularization
    loss += cfg.lam_reg * np.sum(x ** 2)
    return float(loss)

# -- main --

def main():
    cfg = VoteModelConfig()
    rng = np.random.default_rng(RANDOM_SEED)

    view_long = load_viewership_long()
    viewer = build_viewer_lookup(view_long)

    # starting guesses
    x0 = np.array([-0.25, 0.01, 0.10, 0.15, 0.7, 1.0])

    # adds noise
    x0 += rng.normal(scale=0.02, size=x0.shape)

    # noinspection PyTypeChecker
    res = minimize(
        loss_fn,
        x0,
        args=(cfg, viewer, ANCHOR_EPISODES, SEASON_TOTAL_ANCHORS),
        method="Nelder-Mead",
        options=dict(maxiter=30000),
    )

    params = unpack_params(res.x, cfg)

    print("\nFITTED PARAMETERS")
    for k, v in params.items():
        print(f"{k:>12s}: {v:.4f}")

    with open(OUT_JSON, "w") as f:
        json.dump(
            dict(config=cfg.__dict__, params=params),
            f,
            indent=2,
        )

    print(f"\nSaved model to {OUT_JSON}")

if __name__ == "__main__":
    main()
