from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# -- user config --

RATINGS_CSV = "Data/DWTS_ratings.csv"
FV_CSV = "Results/all_seasons_dynamic_fv.csv"
PARAMS_JSON = "Results/vote_model_params.json"
OUT_CSV = "Results/all_seasons_contestant_votes.csv"

FV_COL = "fv_mean"

# safety - mostly unnecessary but helps resolve float-error issues
RENORMALIZE = True

def load_viewership_long() -> pd.DataFrame:
    df = pd.read_csv(RATINGS_CSV)

    df["season"] = (
        df["season_key"].astype(str)
        .str.replace("season", "", regex=False)
        .astype(int)
    )

    week_cols = [c for c in df.columns if c.startswith("week")]

    long = df.melt(
        id_vars=["season"],
        value_vars=week_cols,
        var_name="week",
        value_name="viewers_millions",
    )

    long["week"] = long["week"].str.replace("week", "").astype(int)
    long["viewers_millions"] = pd.to_numeric(long["viewers_millions"], errors="coerce")
    return long.dropna().reset_index(drop=True)

def build_viewer_lookup(df: pd.DataFrame) -> Dict[Tuple[int, int], float]:
    return {
        (int(r.season), int(r.week)): float(r.viewers_millions)
        for r in df.itertuples(index=False)
    }


# -- model --

@dataclass(frozen=True)
class VoteModelConfig:
    s0: int
    finale_week_cut: int
    floor_base: float
    floor_slope: float

def votes_floor(season: int, cfg: VoteModelConfig) -> float:
    return cfg.floor_base + cfg.floor_slope * (season - 1)

def log_rate(season: int, week: int, p, cfg):
    fs = season - cfg.s0
    fw = np.log(max(1, week))
    late = 1.0 if week >= cfg.finale_week_cut else 0.0
    gamma = p.get(f"gamma_{season}", 0.0)
    return p["alpha"] + p["beta_s"] * fs + p["beta_w"] * fw + p["delta_late"] * late + gamma

def total_votes(vm, season, week, p, cfg):
    raw = vm * 1e6 * np.exp(log_rate(season, week, p, cfg))
    return max(raw, votes_floor(season, cfg))

# -- main --

def main():
    # load model
    with open(PARAMS_JSON) as f:
        optimized_params = json.load(f)

    p = optimized_params["params"]
    c = optimized_params["config"]
    cfg = VoteModelConfig(
        s0=c["s0"],
        finale_week_cut=c["finale_week_cut"],
        floor_base=c["floor_base"],
        floor_slope=c["floor_slope"],
    )

    viewer = build_viewer_lookup(load_viewership_long())
    fv = pd.read_csv(FV_CSV)

    fv["season"] = fv["season"].astype(int)
    fv["week"] = fv["week"].astype(int)

    if RENORMALIZE:
        s = fv.groupby(["season", "week"])[FV_COL].transform("sum")
        fv[FV_COL] = np.where(s > 0, fv[FV_COL] / s, fv[FV_COL])

    totals = []
    for (s, w), vm in viewer.items():
        totals.append((s, w, total_votes(vm, s, w, p, cfg)))

    totals_df = pd.DataFrame(
        totals, columns=["season", "week", "total_votes_week"]
    )

    out = fv.merge(totals_df, on=["season", "week"], how="left")
    out["contestant_votes"] = out["total_votes_week"] * out[FV_COL]
    out["contestant_votes_millions"] = out["contestant_votes"] / 1e6

    out.to_csv(OUT_CSV, index=False)
    print(f"Saved -> {OUT_CSV}")

if __name__ == "__main__":
    main()
