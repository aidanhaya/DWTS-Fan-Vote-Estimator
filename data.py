import pandas as pd

# returns an array of column names for judge-week scores

def judge_cols_for_week(df, week):
    prefix = f"week{week}_judge"
    return [c for c in df.columns if c.startswith(prefix) and c.endswith("_score")]

# returns a df with sums of all judge scores per contestant for a specified week
# returns None if input is invalid
# returns 0 if no dances that week (non-active week)

def judge_total_for_week(df, week):
    cols = judge_cols_for_week(df, week)
    if not cols:
        return None
    return (
        df[cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .sum(axis=1)
    )

# boolean mask to convert non-active weeks to 0, active weeks to 1
# None = None

def active_mask(df, week):
    jt = judge_total_for_week(df, week)
    if jt is None:
        return None
    return jt > 0

# returns list of eliminated competitor indices by
# checking their status in the next week
# returns empty array if invalid inputs

def eliminated_indices(df, week):
    active_w = active_mask(df, week)
    active_next = active_mask(df, week + 1)

    if active_w is None or active_next is None:
        return []

    eliminated = active_w & (~active_next) # ~ flips boolean
    return list(df.index[eliminated])

# returns dictionary of contestant data for a specified week

def build_week_packet(df_season, week, rule="percent"):
    # active contestants
    mask = active_mask(df_season, week)
    if mask is None or mask.sum() <= 1:
        return None  # not a valid competitive week

    dfw = df_season.loc[mask].copy()

    # only keeps rows where mask is True
    judge_totals = judge_total_for_week(df_season.loc[mask], week).values

    # who was eliminated
    elim_global = eliminated_indices(df_season, week)

    # map eliminated index/indices into active subset
    active_indices = dfw.index.tolist()
    eliminated_local = [
        active_indices.index(i)
        for i in elim_global
        if i in active_indices
    ]

    # winner position (local to active subset), if known
    winner_local = None
    winner_global = df_season.index[df_season["placement"] == 1].tolist()
    if winner_global:
        w_idx = winner_global[0]
        if w_idx in active_indices:
            winner_local = active_indices.index(w_idx)

    return {
        # active contestants (celebrity names)
        "contestants": dfw["celebrity_name"].tolist(),
        "judge_total": judge_totals,
        "eliminated_pos": eliminated_local,  # list (often length 1)
        "rule": rule,
        "week": week,
        "winner_pos": winner_local
    }

# returns packet of week dictionaries in a specified season

def build_season_packets(df, season, rule):
    # filters to only rows where season matches
    df_season = df[df["season"] == season].reset_index(drop=True)

    packets = []
    week = 1

    # builds week packets and appends to packets array
    # stops building week packets when no more judge columns
    while True:
        cols = judge_cols_for_week(df_season, week)
        if not cols:
            break

        packet = build_week_packet(df_season, week, rule=rule)
        if packet is not None:
            packets.append(packet)

        week += 1

    return packets