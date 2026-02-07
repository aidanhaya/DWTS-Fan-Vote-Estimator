from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from data import judge_total_for_week, active_mask  # type: ignore

# -- hyperparameter construction --

# structure for hyperparameters

@dataclass(frozen=True)
class PFHyperparams:
    n_particles: int = 2000
    ess_frac: float = 0.5
    beta: float = 60.0
    margin: float = 1e-3
    mu0: float = 0.0
    tau0: float = 1.0
    jitter_sd: float = 0.01

# -- utility functions --

# softmax function to normalize FV values
# turns Xi,t (logit) values into relative probabilities

def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)

    # subtracts max for numerical stability (to prevent over/underflow)
    ex = np.exp(logits - m)
    return ex / ex.sum(axis=-1, keepdims=True)

# use sigmoid to create log-likelihoods to prevent underflow
# otherwise, multiplication of tiny probabilities -> 0

def _log_sigmoid(z: np.ndarray) -> np.ndarray:
    # prevents overflow for large negative values
    out = np.empty_like(z, dtype=float)

    # boolean mask to use stable formulas
    pos = z >= 0

    # formula for z >= 0
    out[pos] = -np.log1p(np.exp(-z[pos]))

    # formula for z < 0
    out[~pos] = z[~pos] - np.log1p(np.exp(z[~pos]))
    return out

# returns FV values for each particle at the specified quantile (q)
# v, w are specific to contestant (all particles per contestant)

def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    # safety - should not trigger
    if len(values) == 0:
        return float("nan")

    # sorts values, weights in ascending order
    order = np.argsort(values)
    v = values[order]
    w = weights[order]

    # returns the cumulative weighted mass of particles that reach q
    cw = np.cumsum(w)
    return float(np.interp(q, cw, v))

# -- data packet building --

# returns array of judge_score_week column names for all active weeks

def _judge_cols_for_week(df: pd.DataFrame, week: int) -> List[str]:
    prefix = f"week{week}_judge"
    return [c for c in df.columns if c.startswith(prefix) and c.endswith("_score")]

# returns total judge votes

def _get_judge_total(df: pd.DataFrame, week: int) -> Optional[pd.Series]:
    return judge_total_for_week(df, week)  # type: ignore

# boolean mask for active contestants

def _get_active_mask(df: pd.DataFrame, week: int) -> Optional[pd.Series]:
    return active_mask(df, week)

# returns total active weeks

def _infer_max_week_from_columns(df: pd.DataFrame) -> int:
    max_w = 0
    for c in df.columns:
        if c.startswith("week") and "_judge" in c and c.endswith("_score"):
            # format week{w}_judge{j}_score
            w = int(c.split("_")[0][4:])
            max_w = max(max_w, w)
    return max_w

# uses boolean mask to get sums and determine week elim type

def _season_week_type(df_s: pd.DataFrame, week: int) -> str:
    """Heuristic week type string. Used for reporting only."""
    am = _get_active_mask(df_s, week)
    am_next = _get_active_mask(df_s, week + 1)
    if am is None:
        return "unknown"
    if am_next is None:
        return "finale_or_last"
    elim = (am & (~am_next)).sum()
    if elim == 0:
        return "no_elim"
    return "elim" if elim == 1 else "multi_elim"

# builds per-week season packets that include:
# week, contestants (list) active that week, judge_share,
# delta_judge_share, eliminated (list) that week,
# survivors (list) that week, week_type, winner

def build_season_packets_dynamic(df: pd.DataFrame, season: int) -> List[Dict[str, Any]]:
    df_s = df[df["season"] == season].copy()
    df_s = df_s.rename(columns={"celebrity_name": "contestant"})

    # safety - should not trigger
    if df_s.empty:
        return []

    max_week = _infer_max_week_from_columns(df_s)

    # safety - should not trigger
    if max_week == 0:
        return []

    # track last judge_share for each contestant (only when active)
    last_share: Dict[str, float] = {}

    # initialized empty array with type hint
    packets: List[Dict[str, Any]] = []

    for week in range(1, max_week + 1):
        am = _get_active_mask(df_s, week)
        if am is None:
            continue

        active_rows = df_s[am].copy()
        if active_rows.empty:
            continue

        # gets contestants list by using boolean mask
        # to determine active contestants
        contestants = active_rows["contestant"].astype(str).tolist()

        jt = _get_judge_total(active_rows, week)
        if jt is None:
            continue

        # sets all values to numbers, coerces garbage to NaN
        # converts NaN values to 0
        jt = pd.to_numeric(jt, errors="coerce").fillna(0.0)

        # safety - should not trigger
        if float(jt.sum()) <= 0:
            continue

        # normalizes judge share
        judge_share = (jt / jt.sum()).to_numpy(dtype=float)

        # delta judge share vs last active week
        delta = np.zeros_like(judge_share)
        for i, name in enumerate(contestants):
            prev = last_share.get(name, judge_share[i])  # if first time seen, delta=0
            delta[i] = judge_share[i] - prev
            last_share[name] = judge_share[i]

        # eliminations inferred by next-week inactivity
        am_next = _get_active_mask(df_s, week + 1)
        eliminated: List[str] = []
        survivors: List[str] = contestants.copy()
        if am_next is not None:
            next_active_names = set(df_s[am_next]["contestant"].astype(str).tolist())
            eliminated = [n for n in contestants if n not in next_active_names]
            survivors = [n for n in contestants if n in next_active_names]

        # finale winner - use placement==1 in this week
        winner = None
        pls = pd.to_numeric(active_rows["placement"], errors="coerce")
        if (pls == 1).sum() == 1:
            winner = str(active_rows.loc[pls == 1, "contestant"].iloc[0])

        packets.append(
            dict(
                season=season,
                week=week,
                contestants=contestants,
                judge_share=judge_share,
                delta_judge_share=delta,
                eliminated=eliminated,
                survivors=survivors,
                week_type=_season_week_type(df_s, week),
                winner=winner,
            )
        )

    return packets

# -- particle filter --

# per season, returns:
# [1] season_df: season, week, contestant, week_type, judge_share,
# fv_mean, fv_q05, fv_q95, combined_mean, is_eliminated
# [2] season_log_evidence (float)

def run_particle_filter_season(
    packets: List[Dict[str, Any]],
    alpha: float,
    sigma: float,
    hp: PFHyperparams = PFHyperparams(),
    rng: Optional[np.random.Generator] = None,
    store_trace: bool = False,
) -> Tuple[pd.DataFrame, float, Optional[Dict[int, Dict[str, Any]]]]:

    # deterministic results if no rng passed
    if rng is None:
        rng = np.random.default_rng(0)

    # safety - should not trigger
    if not packets:
        return pd.DataFrame(), 0.0, ({} if store_trace else None)

    N = hp.n_particles
    ess_threshold = hp.ess_frac * N

    # represent particle state as dict[contestant, Xi,t] - list length N
    particles: List[Dict[str, float]] = []

    # initialize uniform weights (1/N)
    weights = np.ones(N, dtype=float) / N

    # initialize from week 1 active contestants in first packet
    init_names = packets[0]["contestants"]
    for _ in range(N):
        x0 = {name: float(rng.normal(hp.mu0, hp.tau0)) for name in init_names}
        particles.append(x0)

    season_log_evidence = 0.0
    rows: List[Dict[str, Any]] = []
    trace: Optional[Dict[int, Dict[str, Any]]] = {} if store_trace else None

    for pkt in packets:
        week = int(pkt["week"])
        names = pkt["contestants"]
        judge_share = np.asarray(pkt["judge_share"], dtype=float)
        delta_j = np.asarray(pkt["delta_judge_share"], dtype=float)

        # propagate: Xi,t = Xi,t-1 + alpha * delta_j + noise
        for k in range(N):
            state = particles[k]

            # safety (new contestants)
            for name in names:
                if name not in state:
                    state[name] = float(rng.normal(hp.mu0, hp.tau0))

            # update only current active contestants
            noise = rng.normal(0.0, sigma, size=len(names))
            for i, name in enumerate(names):
                state[name] = state[name] + alpha * float(delta_j[i]) + float(noise[i])

        # compute FV particles + combined particles for this week
        # matrix of particles x contestants
        x_mat = np.zeros((N, len(names)), dtype=float)
        for k in range(N):
            st = particles[k]
            x_mat[k, :] = [st[name] for name in names]

        fv_mat = _stable_softmax(x_mat)
        combined_mat = fv_mat + judge_share[None, :]

        # likelihood update if elimination or winner is observed
        eliminated = pkt["eliminated"]
        survivors = pkt["survivors"]
        winner = pkt.get("winner", None)

        # build index lists
        name_to_idx = {n: i for i, n in enumerate(names)}
        elim_idx = [name_to_idx[n] for n in eliminated if n in name_to_idx]
        surv_idx = [name_to_idx[n] for n in survivors if n in name_to_idx]

        # finale winner constraint (winner beats everyone else in this week)
        if winner is not None and winner in name_to_idx:
            w_idx = name_to_idx[winner]
            # treat everyone else as eliminated vs winner as sole survivor
            elim_idx = [i for i in range(len(names)) if i != w_idx]
            surv_idx = [w_idx]

        if len(elim_idx) > 0 and len(surv_idx) > 0:
            # compute log-likelihood per particle:
            # sum_{e in E} sum_{s in S} log(sigmoid(beta*(c_s - c_e - m)))
            # rows = particles; columns = contestants
            # [:, surv_idx] = sum of all contestant combined scores
            cS = combined_mat[:, surv_idx]
            cE = combined_mat[:, elim_idx]
            # pairwise differences: broadcast to (N, |S|, |E|)
            diff = cS[:, :, None] - cE[:, None, :] - hp.margin
            log_terms = _log_sigmoid(hp.beta * diff)

            # log likelihood summed per particle
            logL = log_terms.sum(axis=(1, 2))

            # update weights in log space
            logw = np.log(weights + 1e-300) + logL

            # max logw for numerical stability
            mlogw = np.max(logw)
            Z = np.exp(logw - mlogw).sum()
            delta_logZ = float(mlogw + np.log(Z))
            season_log_evidence += delta_logZ

            # normalize weights
            weights = np.exp(logw - delta_logZ)
            weights = weights / weights.sum()

        # ESS + resample
        ess = 1.0 / np.sum(weights ** 2)
        if ess < ess_threshold:
            # creates particle cloud by copying high-weight particles multiple times
            # low weight particles disappear
            idx = rng.choice(np.arange(N), size=N, replace=True, p=weights)
            particles = [particles[i].copy() for i in idx]
            weights = np.ones(N, dtype=float) / N

            # optional jitter
            if hp.jitter_sd and hp.jitter_sd > 0:
                for k in range(N):
                    st = particles[k]
                    for name in names:
                        st[name] = st[name] + float(rng.normal(0.0, hp.jitter_sd))

        if trace is not None:
            # Store combined particles and weights for validation.
            # float32 saves a lot of RAM; keep float64 if you prefer.
            trace[week] = {
                "season": int(pkt["season"]),
                "week": week,
                "contestants": list(names),
                "eliminated": list(pkt["eliminated"]),
                "survivors": list(pkt["survivors"]),
                "winner": pkt.get("winner", None),
                "judge_share": judge_share.astype(np.float32, copy=True),
                "combined_particles": combined_mat.astype(np.float32, copy=True),  # (N, n)
                "weights": weights.astype(np.float32, copy=True),  # (N,)
            }

        # posterior summaries per contestant
        for i, name in enumerate(names):
            fv_i = fv_mat[:, i]
            comb_i = combined_mat[:, i]
            w = weights
            fv_mean = float(np.sum(w * fv_i))
            comb_mean = float(np.sum(w * comb_i))
            q05 = _weighted_quantile(fv_i, w, 0.05)
            q95 = _weighted_quantile(fv_i, w, 0.95)

            rows.append(
                dict(
                    season=int(pkt["season"]),
                    week=week,
                    contestant=name,
                    week_type=pkt["week_type"],
                    judge_share=float(judge_share[i]),
                    fv_mean=fv_mean,
                    fv_q05=q05,
                    fv_q95=q95,
                    combined_mean=comb_mean,
                    is_eliminated=int(name in pkt["eliminated"]),
                )
            )

    season_df = pd.DataFrame(rows)
    season_df = season_df.sort_values(["season", "week", "combined_mean"], ascending=[True, True, False]).reset_index(drop=True)
    return season_df, season_log_evidence, (trace if store_trace else None)


# (alpha, sigma) grid search
# returns df of TLE based on (alpha, sigma)

def grid_search_alpha_sigma(
    df: pd.DataFrame,
    alphas: Tuple[float, ...],
    sigmas: Tuple[float, ...],
    hp: PFHyperparams = PFHyperparams(),
    seed: int = 0,
) -> pd.DataFrame:
    seasons = sorted(df["season"].dropna().unique().astype(int).tolist())
    results = []

    for alpha in alphas:
        for sigma in sigmas:
            total_log_evidence = 0.0
            rng = np.random.default_rng(seed)

            for season in seasons:
                packets = build_season_packets_dynamic(df, season)
                _, logev, _ = run_particle_filter_season(packets, alpha, sigma, hp=hp, rng=rng, store_trace=False)
                total_log_evidence += logev

            results.append(dict(alpha=float(alpha), sigma=float(sigma), total_log_evidence=float(total_log_evidence)))

    out = pd.DataFrame(results).sort_values("total_log_evidence", ascending=False).reset_index(drop=True)
    return out

# returns df with FV estimation values
# logs df to csv - all_seasons_dynamic_fv.csv
# specifically for fixed (alpha, sigma)

def run_all_seasons_dynamic_fixed(
    csv_path: str,
    out_csv_path: str,
    alpha: float,
    sigma: float,
    hp: PFHyperparams = PFHyperparams(),
    seed: int = 0,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"celebrity_name": "contestant"})

    seasons = sorted(df["season"].dropna().unique().astype(int).tolist())

    all_rows = []
    rng = np.random.default_rng(seed)

    for season in seasons:
        packets = build_season_packets_dynamic(df, season)
        season_df, _, _ = run_particle_filter_season(packets, alpha, sigma, hp=hp, rng=rng, store_trace=False)
        if not season_df.empty:
            all_rows.append(season_df)

    out = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    out.to_csv(out_csv_path, index=False)
    return out

# logs best (alpha, sigma) results out of all grid options

def run_all_seasons_dynamic(
    csv_path: str,
    out_csv_path: str,
    alphas: Tuple[float, ...],
    sigmas: Tuple[float, ...],
    hp: PFHyperparams = PFHyperparams(),
    seed: int = 0,
) -> Tuple[pd.DataFrame, Tuple[float, float]]:
    df = pd.read_csv(csv_path)
    search = grid_search_alpha_sigma(df, alphas=alphas, sigmas=sigmas, hp=hp, seed=seed)
    best_alpha = float(search.iloc[0]["alpha"])
    best_sigma = float(search.iloc[0]["sigma"])
    print(f"Best (alpha, sigma): ({best_alpha}, {best_sigma})")
    print(search.head(10).to_string(index=False))

    out = run_all_seasons_dynamic_fixed(csv_path, out_csv_path, best_alpha, best_sigma, hp=hp, seed=seed)
    print(f"Saved: {out_csv_path}")
    return out, (best_alpha, best_sigma)

# -- sanity checks --

# checks csv for normalization, consistency, interval validity

def sanity_check_dynamic_csv(csv_path: str) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)

    required = {"season","week","contestant","judge_share","fv_mean","fv_q05","fv_q95","combined_mean"}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # checks normalization per season-week
    fv_sum = df.groupby(["season","week"])["fv_mean"].sum()
    j_sum = df.groupby(["season","week"])["judge_share"].sum()

    # checks combined consistency
    comb_err = (df["combined_mean"] - (df["judge_share"] + df["fv_mean"])).abs()

    # checks interval validity
    interval_ok = (df["fv_q05"] <= df["fv_mean"]) & (df["fv_mean"] <= df["fv_q95"]) & (df["fv_q05"] >= 0) & (df["fv_q95"] <= 1)

    widths = (df["fv_q95"] - df["fv_q05"]).astype(float)

    violations = {
        "fv_sum_not_1": int(((fv_sum - 1.0).abs() > 1e-6).sum()),
        "judge_sum_not_1": int(((j_sum - 1.0).abs() > 1e-6).sum()),
        "combined_inconsistent": int((comb_err > 1e-6).sum()),
        "interval_invalid": int((~interval_ok).sum()),
        "nan_rows": int(df.isna().any(axis=1).sum()),
    }

    summary = {
        "fv_sum_stats": fv_sum.describe().to_dict(),
        "judge_sum_stats": j_sum.describe().to_dict(),
        "combined_abs_error_stats": comb_err.describe().to_dict(),
        "fv_interval_width_stats": widths.describe().to_dict(),
        "violations": violations,
        "n_rows": int(len(df)),
        "n_season_weeks": int(df.groupby(["season","week"]).ngroups),
    }
    return summary

# logs sanity report

def print_sanity_report(summary: Dict[str, Any]) -> None:
    v = summary["violations"]
    print("Sanity check report")
    print("-------------------")
    print(f"Rows: {summary['n_rows']}, season-weeks: {summary['n_season_weeks']}")
    print("Violations:")
    for k, val in v.items():
        print(f"  {k}: {val}")

    print("\nFV sum stats (should be 1.0):")
    d = summary["fv_sum_stats"]
    print(f"  min={d['min']:.6f}  max={d['max']:.6f}  std={d['std']:.3e}")

    print("Judge share sum stats (should be 1.0):")
    d = summary["judge_sum_stats"]
    print(f"  min={d['min']:.6f}  max={d['max']:.6f}  std={d['std']:.3e}")

    print("Combined consistency |combined - (judge+fv)|:")
    d = summary["combined_abs_error_stats"]
    print(f"  max={d['max']:.3e}  mean={d['mean']:.3e}")

    print("FV interval width (q95-q05):")
    d = summary["fv_interval_width_stats"]
    print(f"  median={d['50%']:.3f}  mean={d['mean']:.3f}  p75={d['75%']:.3f}  max={d['max']:.3f}")

# -- validation tests --

def _week_elimination_probability(trace_week: Dict[str, Any]) -> Optional[float]:
    # probability that all survivors beat all eliminated by combined score,
    # estimated by seq monte-carlo
    eliminated = trace_week.get("eliminated", [])
    survivors = trace_week.get("survivors", [])
    winner = trace_week.get("winner", None)

    names = trace_week["contestants"]
    combined = trace_week["combined_particles"]  # (N, n)

    name_to_idx = {n: i for i, n in enumerate(names)}

    # winner constraint: treat winner as sole survivor and all others as eliminated
    if winner is not None and winner in name_to_idx:
        w_idx = name_to_idx[winner]
        elim_idx = [i for i in range(len(names)) if i != w_idx]
        surv_idx = [w_idx]
    else:
        elim_idx = [name_to_idx[n] for n in eliminated if n in name_to_idx]
        surv_idx = [name_to_idx[n] for n in survivors if n in name_to_idx]

    if len(elim_idx) == 0 or len(surv_idx) == 0:
        return None

    cS = combined[:, surv_idx]  # (N, |S|)
    cE = combined[:, elim_idx]  # (N, |E|)
    # check all pairwise survivor > eliminated for each particle
    ok = (cS[:, :, None] > cE[:, None, :]).all(axis=(1, 2))
    return float(ok.mean())

def _week_winner_probability(trace_week: Dict[str, Any]) -> Optional[float]:
    # probability winner has max combined score
    winner = trace_week.get("winner", None)
    if winner is None:
        return None
    names = trace_week["contestants"]
    combined = trace_week["combined_particles"]
    try:
        w_idx = names.index(winner)
    except ValueError:
        return None
    is_win = (combined[:, w_idx] == combined.max(axis=1))
    return float(is_win.mean())

def validate_model(
    data_csv_path: str,
    alpha: float,
    sigma: float,
    hp: PFHyperparams,
    seed: int = 0,
) -> Dict[str, Any]:

    df = pd.read_csv(data_csv_path)
    df = df.rename(columns={"celebrity_name": "contestant"})
    seasons = sorted(df["season"].dropna().unique().astype(int).tolist())
    rng = np.random.default_rng(seed)

    elim_probs: List[float] = []
    winner_probs: List[float] = []
    eliminated_ranks: List[int] = []

    for season in seasons:
        packets = build_season_packets_dynamic(df, season)
        season_df, _, trace = run_particle_filter_season(
            packets, alpha, sigma, hp=hp, rng=rng, store_trace=True
        )
        if season_df.empty or trace is None:
            continue

        # posterior mean ranks per week
        for week, tw in trace.items():
            p_elim = _week_elimination_probability(tw)
            if p_elim is not None:
                elim_probs.append(p_elim)

            p_win = _week_winner_probability(tw)
            if p_win is not None:
                winner_probs.append(p_win)

            # eliminated rank diagnostic using posterior mean combined from season_df
            wk_df = season_df[(season_df["season"] == season) & (season_df["week"] == week)].copy()
            if wk_df.empty:
                continue
            wk_df = wk_df.sort_values("combined_mean", ascending=False).reset_index(drop=True)
            elim_rows = wk_df[wk_df.get("is_eliminated", 0) == 1]
            # (may be multiple eliminations)
            for idx in elim_rows.index.tolist():
                eliminated_ranks.append(int(idx + 1))  # 1=best

    # summaries
    def _summ(xs: List[float]) -> Dict[str, float]:
        if not xs:
            return {}
        arr = np.asarray(xs, dtype=float)
        return {
            "count": float(len(arr)),
            "mean": float(arr.mean()),
            "p10": float(np.quantile(arr, 0.10)),
            "p25": float(np.quantile(arr, 0.25)),
            "median": float(np.quantile(arr, 0.50)),
            "p75": float(np.quantile(arr, 0.75)),
            "p90": float(np.quantile(arr, 0.90)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "elimination_probabilities": elim_probs,
        "winner_probabilities": winner_probs,
        "elimination_prob_summary": _summ(elim_probs),
        "winner_prob_summary": _summ(winner_probs),
        "eliminated_ranks": eliminated_ranks,
        "eliminated_rank_summary": {
            "count": int(len(eliminated_ranks)),
            "mean": float(np.mean(eliminated_ranks)) if eliminated_ranks else float("nan"),
            "median": float(np.median(eliminated_ranks)) if eliminated_ranks else float("nan"),
            "p75": float(np.quantile(eliminated_ranks, 0.75)) if eliminated_ranks else float("nan"),
            "max": int(np.max(eliminated_ranks)) if eliminated_ranks else 0,
        },
    }

def print_validation_report(report: Dict[str, Any]) -> None:
    print("Validation report")
    print("-----------------")

    e = report.get("elimination_prob_summary", {})
    if e:
        print("Posterior predictive elimination probability (per elim week):")
        print(f"  count={int(e['count'])}  mean={e['mean']:.3f}  median={e['median']:.3f}  p10={e['p10']:.3f}  p90={e['p90']:.3f}  min={e['min']:.3f}")

    w = report.get("winner_prob_summary", {})
    if w:
        print("Winner probability (weeks with winner info):")
        print(f"  count={int(w['count'])}  mean={w['mean']:.3f}  median={w['median']:.3f}  min={w['min']:.3f}  max={w['max']:.3f}")

    r = report.get("eliminated_rank_summary", {})
    if r and r.get("count", 0) > 0:
        print("Eliminated contestant rank by posterior mean combined (1=best):")
        print(f"  count={r['count']}  mean={r['mean']:.2f}  median={r['median']:.2f}  p75={r['p75']:.2f}  max={r['max']}")

# -- settings --

def main() -> None:

    DATA_CSV = "Data/2026_MCM_Problem_C_Data_edited.csv"
    OUT_CSV  = "Results/all_seasons_dynamic_fv.csv"   # where to save PF summaries
    CHECK_CSV = "Results/all_seasons_dynamic_fv.csv"  # which CSV to sanity-check

    # best params
    ALPHA = 1.5
    SIGMA = 0.30

    # particle filter hyperparams
    hp = PFHyperparams(
        n_particles=5000,
        ess_frac=0.5,
        beta=60.0, # sharpness middle-ground
        margin=1e-3,
        mu0=0.0,
        tau0=1.0,
        jitter_sd=0.01,
    )
    SEED = 0

    RUN_MODEL = True
    RUN_SANITY = True
    RUN_VALIDATE = True

    if RUN_MODEL:
        run_all_seasons_dynamic_fixed(
            csv_path=DATA_CSV,
            out_csv_path=OUT_CSV,
            alpha=ALPHA,
            sigma=SIGMA,
            hp=hp,
            seed=SEED,
        )
        print(f"Saved: {OUT_CSV}")

    if RUN_SANITY:
        summary = sanity_check_dynamic_csv(CHECK_CSV)
        print_sanity_report(summary)

    if RUN_VALIDATE:
        rep = validate_model(
            data_csv_path=DATA_CSV,
            alpha=ALPHA,
            sigma=SIGMA,
            hp=hp,
            seed=SEED,
        )
        print_validation_report(rep)

if __name__ == "__main__":
    main()
