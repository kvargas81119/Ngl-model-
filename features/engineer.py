"""
Feature engineering pipeline.
Builds a rich feature set from raw NST stats for use in prop models.
Covers: rolling averages, situation splits, opponent adjustments,
game state, usage context, and derived efficiency metrics.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Column name normalizer
# ──────────────────────────────────────────────────────────────────────────────

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and snake_case all column names."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Per-60 conversion
# ──────────────────────────────────────────────────────────────────────────────

def add_per60(df: pd.DataFrame, cols: list, toi_col: str = "toi") -> pd.DataFrame:
    """Add per-60-minute versions of counting stats."""
    df = df.copy()
    toi = df[toi_col].replace(0, np.nan)
    for col in cols:
        if col in df.columns:
            df[f"{col}_p60"] = df[col] / toi * 60
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Rolling window features from game logs
# ──────────────────────────────────────────────────────────────────────────────

def rolling_features(
    df: pd.DataFrame,
    stat_cols: list,
    windows: list = [3, 5, 10, 20],
    player_col: str = "player",
    date_col: str = "game_date",
) -> pd.DataFrame:
    """
    Compute rolling mean, std, and exponentially weighted mean (EWM)
    for each stat over multiple lookback windows.
    Rows are sorted by player + date before rolling.
    """
    df = df.copy().sort_values([player_col, date_col])

    for col in stat_cols:
        if col not in df.columns:
            continue
        grp = df.groupby(player_col)[col]

        for w in windows:
            df[f"{col}_roll{w}m"] = grp.transform(
                lambda x: x.shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
            )
            df[f"{col}_roll{w}std"] = grp.transform(
                lambda x: x.shift(1).rolling(w, min_periods=max(2, w // 2)).std()
            )

        # EWM — exponentially decaying recency weight
        df[f"{col}_ewm"] = grp.transform(
            lambda x: x.shift(1).ewm(span=10, min_periods=1).mean()
        )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Situation splits
# ──────────────────────────────────────────────────────────────────────────────

def build_situation_splits(dfs: dict) -> pd.DataFrame:
    """
    Merge situation-specific DataFrames into one wide player row.
    dfs: {'all': df_all, '5v5': df_5v5, '5v4': df_pp, '4v5': df_pk}
    Returns a wide DF with suffixed columns per situation.
    """
    frames = []
    for sit, df in dfs.items():
        if df.empty:
            continue
        df = normalize_columns(df).copy()
        id_cols = [c for c in ["player", "team", "position", "season", "gp"] if c in df.columns]
        other_cols = [c for c in df.columns if c not in id_cols and c not in
                      ("situation", "stat_type", "rate_type", "score_state", "location", "season_type")]
        df_sub = df[id_cols + other_cols].copy()
        df_sub = df_sub.rename(columns={c: f"{c}_{sit}" for c in other_cols})
        frames.append(df_sub)

    if not frames:
        return pd.DataFrame()

    merged = frames[0]
    for f in frames[1:]:
        key = [c for c in ["player", "team", "season"] if c in merged.columns and c in f.columns]
        merged = merged.merge(f, on=key, how="outer", suffixes=("", "_dup"))
        dup_cols = [c for c in merged.columns if c.endswith("_dup")]
        merged = merged.drop(columns=dup_cols)

    return merged


# ──────────────────────────────────────────────────────────────────────────────
# Efficiency / advanced derived metrics
# ──────────────────────────────────────────────────────────────────────────────

def add_efficiency_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived efficiency metrics on situation-split wide DF.
    """
    df = df.copy()

    # Shot quality — individual
    for sit in ["all", "5v5", "5v4", "4v5", "ev"]:
        shots = df.get(f"shots_{sit}")
        icf   = df.get(f"icf_{sit}")
        iscf  = df.get(f"iscf_{sit}")
        ihdcf = df.get(f"ihdcf_{sit}")
        goals = df.get(f"goals_{sit}")

        if shots is not None and icf is not None:
            df[f"shot_to_cf_ratio_{sit}"] = shots / icf.replace(0, np.nan)
        if iscf is not None and icf is not None:
            df[f"sc_to_cf_ratio_{sit}"] = iscf / icf.replace(0, np.nan)
        if ihdcf is not None and iscf is not None:
            df[f"hd_to_sc_ratio_{sit}"] = ihdcf / iscf.replace(0, np.nan)
        if goals is not None and shots is not None:
            df[f"shooting_pct_{sit}"] = goals / shots.replace(0, np.nan)

    # TOI usage
    toi_all = df.get("toi_all")
    toi_pp  = df.get("toi_5v4")
    toi_pk  = df.get("toi_4v5")
    toi_5v5 = df.get("toi_5v5")
    if all(v is not None for v in [toi_all, toi_pp, toi_pk, toi_5v5]):
        df["pp_toi_pct"]  = toi_pp  / toi_all.replace(0, np.nan)
        df["pk_toi_pct"]  = toi_pk  / toi_all.replace(0, np.nan)
        df["ev_toi_pct"]  = toi_5v5 / toi_all.replace(0, np.nan)

    # Assist type split
    fa = df.get("first_assists_all")
    sa = df.get("second_assists_all")
    if fa is not None and sa is not None:
        df["primary_assist_rate"] = fa / (fa + sa).replace(0, np.nan)

    # Takeaway / giveaway ratio
    tk = df.get("takeaways_all")
    gv = df.get("giveaways_all")
    if tk is not None and gv is not None:
        df["tk_to_gv_ratio"] = tk / gv.replace(0, np.nan)

    # Point share (IPP proxy)
    pts = df.get("total_points_all")
    gf  = df.get("gf_all")    # on-ice GF
    if pts is not None and gf is not None:
        df["ipp_proxy"] = pts / gf.replace(0, np.nan)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Opponent strength adjustment
# ──────────────────────────────────────────────────────────────────────────────

def opponent_adjustment(
    player_df: pd.DataFrame,
    team_df: pd.DataFrame,
    stat_cols: list,
) -> pd.DataFrame:
    """
    Adjust per-game player stats by opponent defensive strength.
    Uses opponent's season-average SA/60 (or xGA/60) as a denominator.
    Simple multiplicative adjustment: adj_stat = raw_stat * (league_avg / opp_avg).
    """
    if team_df.empty or player_df.empty:
        return player_df

    df = player_df.copy()

    # Opponent's defensive stats per 60 from team DF
    if "sa" in team_df.columns and "toi" in team_df.columns:
        opp_def = (
            team_df.groupby("team")
            .apply(lambda x: (x["sa"].sum() / x["toi"].sum() * 60) if x["toi"].sum() > 0 else np.nan)
            .rename("opp_sa_p60")
        )
        league_avg = opp_def.mean()

        df = df.merge(
            opp_def.reset_index().rename(columns={"team": "opponent"}),
            on="opponent",
            how="left",
        )

        for col in stat_cols:
            if col in df.columns:
                adj_factor = league_avg / df["opp_sa_p60"].replace(0, np.nan)
                df[f"{col}_adj"] = df[col] * adj_factor

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Game-state / score-state features
# ──────────────────────────────────────────────────────────────────────────────

def add_game_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive game-state features from per-game log data:
    - projected TOI by situation
    - score-differential impact (trailing teams shoot more, etc.)
    - home/away split
    """
    df = df.copy()

    # Binary flags
    if "home_away" in df.columns:
        df["is_home"] = (df["home_away"].str.upper() == "H").astype(int)

    if "score_diff" in df.columns:
        df["is_trailing"] = (df["score_diff"] < 0).astype(int)
        df["is_leading"]  = (df["score_diff"] > 0).astype(int)
        df["is_tied"]     = (df["score_diff"] == 0).astype(int)
        df["abs_score_diff"] = df["score_diff"].abs()

    # Situation TOI fractions
    toi_cols = [c for c in df.columns if c.startswith("toi")]
    if "toi" in df.columns and len(toi_cols) > 1:
        base = df["toi"].replace(0, np.nan)
        for col in toi_cols:
            if col != "toi":
                df[f"frac_{col}"] = df[col] / base

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Master feature builder
# ──────────────────────────────────────────────────────────────────────────────

COUNTING_STATS = [
    "goals", "total_assists", "first_assists", "second_assists", "total_points",
    "shots", "hits", "shots_blocked", "giveaways", "takeaways",
    "faceoffs_won", "faceoffs_lost", "pim", "icf", "iff", "iscf", "ihdcf",
    "cf", "ca", "ff", "fa", "sf", "sa", "gf", "ga", "xgf", "xga",
    "hdcf", "hdca", "scf", "sca",
]


class FeatureEngineer:
    """
    Orchestrates the full feature engineering pipeline.

    Usage:
        fe = FeatureEngineer()
        features_df = fe.build_season_features(situation_dfs)
        rolling_df  = fe.build_game_log_features(game_log_df)
    """

    def __init__(self, windows: list = None):
        self.windows = windows or [3, 5, 10, 20]

    def build_season_features(self, situation_dfs: dict) -> pd.DataFrame:
        """
        Build season-level features from situation-split NST data.
        situation_dfs: {'all': df, '5v5': df, '5v4': df, '4v5': df, 'ev': df}
        """
        wide = build_situation_splits(situation_dfs)
        if wide.empty:
            return wide

        wide = add_efficiency_metrics(wide)

        # Per-60 rates for all situations' counting stats
        for sit in ["all", "5v5", "5v4", "4v5", "ev"]:
            toi_col = f"toi_{sit}"
            if toi_col not in wide.columns:
                continue
            cols = [f"{c}_{sit}" for c in COUNTING_STATS if f"{c}_{sit}" in wide.columns]
            wide = add_per60(wide, [f"{c}_{sit}" for c in COUNTING_STATS
                                    if f"{c}_{sit}" in wide.columns], toi_col=toi_col)

        return wide

    def build_game_log_features(
        self,
        game_log_df: pd.DataFrame,
        team_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Build game-by-game features from raw game logs.
        Includes rolling stats, game-state features, and opponent adjustments.
        """
        if game_log_df.empty:
            return game_log_df

        df = normalize_columns(game_log_df)
        df = add_game_state_features(df)

        stat_cols = [c for c in COUNTING_STATS if c in df.columns]
        df = add_per60(df, stat_cols)
        df = rolling_features(df, stat_cols + [f"{c}_p60" for c in stat_cols
                                                if f"{c}_p60" in df.columns],
                               windows=self.windows)

        if team_df is not None and not team_df.empty:
            adj_cols = ["shots", "goals", "total_points", "shots_blocked", "hits"]
            df = opponent_adjustment(df, normalize_columns(team_df), adj_cols)

        return df

    def build_prop_features(
        self,
        player: str,
        prop_type: str,
        game_log_df: pd.DataFrame,
        season_wide_df: Optional[pd.DataFrame] = None,
        n_recent: int = 20,
    ) -> dict:
        """
        Build the feature dict for a single player/prop prediction.
        Returns a flat dict of features suitable for model input.
        """
        prop_stat_map = {
            "shots":    ["shots", "icf", "iff", "iscf", "ihdcf"],
            "goals":    ["goals", "shots", "sh_pct", "ihdcf"],
            "assists":  ["total_assists", "first_assists", "second_assists", "total_points"],
            "points":   ["total_points", "goals", "total_assists"],
            "toi":      ["toi", "toi_5v5", "toi_pp", "toi_pk"],
            "hits":     ["hits"],
            "blocks":   ["shots_blocked"],
        }

        relevant = prop_stat_map.get(prop_type, [prop_type])
        df = game_log_df[game_log_df["player"] == player].copy()
        if df.empty:
            return {}

        df = df.sort_values("game_date").tail(n_recent)
        features = {}

        for stat in relevant:
            if stat in df.columns:
                vals = df[stat].dropna().values
                if len(vals) == 0:
                    continue
                features[f"{stat}_mean"]   = float(np.mean(vals))
                features[f"{stat}_std"]    = float(np.std(vals))
                features[f"{stat}_median"] = float(np.median(vals))
                features[f"{stat}_last3"]  = float(np.mean(vals[-3:])) if len(vals) >= 3 else features[f"{stat}_mean"]
                features[f"{stat}_last5"]  = float(np.mean(vals[-5:])) if len(vals) >= 5 else features[f"{stat}_mean"]
                features[f"{stat}_max"]    = float(np.max(vals))
                features[f"{stat}_min"]    = float(np.min(vals))
                features[f"{stat}_q75"]    = float(np.percentile(vals, 75))
                features[f"{stat}_q25"]    = float(np.percentile(vals, 25))

        # Season-level features
        if season_wide_df is not None and not season_wide_df.empty:
            p_row = season_wide_df[season_wide_df["player"] == player]
            if not p_row.empty:
                row = p_row.iloc[0]
                for col in season_wide_df.columns:
                    if col not in ("player", "team", "position", "season"):
                        try:
                            features[f"season_{col}"] = float(row[col])
                        except (TypeError, ValueError):
                            pass

        return features
