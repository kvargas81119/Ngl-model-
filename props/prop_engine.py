"""
Unified prop prediction engine.

Orchestrates:
  1. Feature extraction from DB / game logs
  2. Bayesian model fitting (player rate posteriors)
  3. Markov game-state simulation (situational TOI)
  4. Monte Carlo joint simulation (all props, correlated)
  5. Opponent & home/away adjustments
  6. Output: full probability distribution + over/under probabilities

Supported props:
  shots | goals | assists | points | toi | hits | blocks
"""

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from models.bayesian import build_bayesian_model, PROP_PRIORS
from models.markov import MarkovStatEstimator, GameStateSimulator
from models.monte_carlo import MonteCarloEngine, OpponentAdjuster, location_factor
from features.engineer import FeatureEngineer, COUNTING_STATS

logger = logging.getLogger(__name__)

ALL_PROPS = ["shots", "goals", "assists", "points", "toi", "hits", "blocks"]

# Map prop name → game log column name
PROP_COL_MAP = {
    "shots":   "shots",
    "goals":   "goals",
    "assists": "total_assists",
    "points":  "total_points",
    "toi":     "toi",
    "hits":    "hits",
    "blocks":  "shots_blocked",
}

# Map prop → which NST situation per-60 columns to use as rates
PROP_RATE_COLS = {
    "shots":   ["shots_all_p60",  "shots_5v5_p60",  "shots_5v4_p60",  "shots_4v5_p60"],
    "goals":   ["goals_all_p60",  "goals_5v5_p60",  "goals_5v4_p60",  "goals_4v5_p60"],
    "assists": ["total_assists_all_p60", "total_assists_5v5_p60", "total_assists_5v4_p60"],
    "points":  ["total_points_all_p60", "total_points_5v5_p60",  "total_points_5v4_p60"],
    "toi":     ["toi_all", "toi_5v5", "toi_5v4", "toi_4v5"],
    "hits":    ["hits_all_p60",   "hits_5v5_p60"],
    "blocks":  ["shots_blocked_all_p60", "shots_blocked_5v5_p60"],
}


class PropPredictor:
    """
    Full prop prediction pipeline for a single player/game.

    Usage:
        predictor = PropPredictor(db)
        result = predictor.predict(
            player="Connor McDavid",
            prop_type="shots",
            line=3.5,
            opponent="BOS",
            is_home=True,
            season="20242025",
        )
    """

    def __init__(self, db=None, n_sim: int = 50_000):
        self.db    = db
        self.n_sim = n_sim
        self.fe    = FeatureEngineer()
        self.mc    = MonteCarloEngine(n_sim=n_sim)

    # ──────────────────────────────────────────────────────────────────────
    # Data loading
    # ──────────────────────────────────────────────────────────────────────

    def _load_game_logs(self, player: str, season: str, n_games: int = 30) -> pd.DataFrame:
        if self.db is not None:
            return self.db.get_game_logs(player=player, season=season, n_games=n_games)
        return pd.DataFrame()

    def _load_season_stats(self, player: str, season: str) -> dict:
        """Load per-60 season stats from DB across all situations."""
        if self.db is None:
            return {}

        stats = {}
        for sit in ["all", "5v5", "5v4", "4v5", "ev"]:
            for st_type in ["std", "oi"]:
                df = self.db.get_player_stats(
                    player=player, season=season,
                    situation=sit, stat_type=st_type, rate_type="per60"
                )
                if df.empty:
                    continue
                row = df.iloc[0]
                for col in df.columns:
                    if col not in ("player", "team", "position", "season", "situation",
                                   "stat_type", "rate_type", "score_state", "location",
                                   "season_type", "id"):
                        key = f"{col}_{sit}" if not col.endswith(f"_{sit}") else col
                        try:
                            stats[key] = float(row[col]) if pd.notna(row[col]) else 0.0
                        except (TypeError, ValueError):
                            pass
        return stats

    def _load_opponent_stats(self, opponent: str, season: str) -> dict:
        """Load opponent's defensive stats for adjustment."""
        if self.db is None:
            return {}
        # Placeholder: load from team-level data in DB
        return {}

    # ──────────────────────────────────────────────────────────────────────
    # Core prediction
    # ──────────────────────────────────────────────────────────────────────

    def predict(
        self,
        player: str,
        prop_type: str,
        line: float,
        opponent: str = "UNK",
        is_home: bool = True,
        season: str = "20242025",
        n_recent: int = 20,
        home_goal_rate: float = 2.55,
        away_goal_rate: float = 2.55,
        opponent_stats: Optional[dict] = None,
    ) -> dict:
        """
        Produce a full probabilistic prop prediction.

        Returns
        -------
        dict with:
          player, prop_type, line, predicted_mean, predicted_std,
          p10, p25, p50, p75, p90, prob_over, prob_under, edge,
          recommendation, model_inputs (debug info)
        """
        if prop_type not in ALL_PROPS:
            raise ValueError(f"Unknown prop_type '{prop_type}'. Must be one of {ALL_PROPS}")

        # 1. Load data
        game_logs    = self._load_game_logs(player, season, n_recent)
        season_stats = self._load_season_stats(player, season)

        # 2. Get per-game observations for this prop
        col = PROP_COL_MAP[prop_type]
        if not game_logs.empty and col in game_logs.columns:
            obs = game_logs[col].dropna().values
        else:
            obs = np.array([])

        # 3. Season mean (prior anchor)
        season_mean = season_stats.get(f"{col}_all_p60") or season_stats.get(f"{col}_all")
        if season_mean is not None and prop_type != "toi":
            # Convert p60 to per-game (assume ~17 min TOI average)
            season_mean = season_mean / 60 * 17
        elif season_mean is None and len(obs) > 0:
            season_mean = float(np.mean(obs))

        # 4. Bayesian model
        bayes_model = build_bayesian_model(prop_type, obs, season_mean)
        bayes_mean  = bayes_model.posterior_mean
        bayes_std   = bayes_model.posterior_std

        # 5. Markov game-state simulation for TOI distribution
        player_rates = {
            f"shots_5v5_p60":  season_stats.get("shots_5v5", 0),
            f"shots_5v4_p60":  season_stats.get("shots_5v4", 0),
            f"shots_4v5_p60":  season_stats.get("shots_4v5", 0),
            f"shots_all_p60":  season_stats.get("shots_all", 0),
            f"hits_5v5_p60":   season_stats.get("hits_5v5",  0),
            f"hits_all_p60":   season_stats.get("hits_all",  0),
            f"shots_blocked_5v5_p60": season_stats.get("shots_blocked_5v5", 0),
            f"toi_5v5":        season_stats.get("toi_5v5",  12.0),
            f"toi_5v4":        season_stats.get("toi_5v4",   2.0),
            f"toi_4v5":        season_stats.get("toi_4v5",   1.5),
            f"toi_all":        season_stats.get("toi_all",  17.0),
        }

        toi_fraction = self._estimate_toi_fraction(season_stats)
        markov = MarkovStatEstimator(
            player_rates=player_rates,
            home_goal_rate=home_goal_rate,
            away_goal_rate=away_goal_rate,
            toi_fraction=toi_fraction,
            n_sim=self.n_sim,
        )
        markov_result = markov.estimate(prop_type)
        toi_samples   = markov_result["samples"] if prop_type == "toi" else None

        # 6. Opponent adjustment
        opp_stats  = opponent_stats or self._load_opponent_stats(opponent, season)
        opp_adj    = OpponentAdjuster(opp_stats)
        opp_factor = opp_adj.adjustment_factor(prop_type)
        loc_factor = location_factor(is_home)

        # 7. Monte Carlo joint simulation
        mc_means = self._build_all_prop_means(season_stats, game_logs)
        mc_stds  = self._build_all_prop_stds(game_logs)
        mc_sims  = self.mc.simulate(
            player_means=mc_means,
            player_stds=mc_stds,
            toi_dist=toi_samples,
            opp_adjustment=opp_factor,
            home_away_factor=loc_factor,
        )

        samples = mc_sims.get(prop_type, np.array([bayes_mean]))

        # 8. Blend Bayesian + MC (ensemble: 40% Bayes, 60% MC)
        if len(samples) > 0:
            mc_mean = float(np.mean(samples))
            mc_std  = float(np.std(samples))
            blend_mean = 0.4 * bayes_mean + 0.6 * mc_mean
            blend_std  = 0.4 * bayes_std  + 0.6 * mc_std
        else:
            blend_mean = bayes_mean
            blend_std  = bayes_std

        # Final prob_over from blended samples
        if len(samples) > 0:
            bayes_samples = bayes_model.sample(self.n_sim)
            final_samples = 0.4 * bayes_samples + 0.6 * samples
            prob_over  = float(np.mean(final_samples > line))
            prob_under = float(np.mean(final_samples < line))
        else:
            prob_over  = bayes_model.prob_over(line)
            prob_under = 1.0 - prob_over

        edge          = blend_mean - line
        recommendation = self._recommend(prob_over, prob_under, edge, prop_type)

        result = {
            "player":          player,
            "prop_type":       prop_type,
            "line":            line,
            "opponent":        opponent,
            "is_home":         is_home,
            "season":          season,
            "predicted_mean":  round(blend_mean, 3),
            "predicted_std":   round(blend_std, 3),
            "p10":             round(float(np.percentile(final_samples if len(samples) > 0 else [blend_mean], 10)), 3),
            "p25":             round(float(np.percentile(final_samples if len(samples) > 0 else [blend_mean], 25)), 3),
            "p50":             round(float(np.percentile(final_samples if len(samples) > 0 else [blend_mean], 50)), 3),
            "p75":             round(float(np.percentile(final_samples if len(samples) > 0 else [blend_mean], 75)), 3),
            "p90":             round(float(np.percentile(final_samples if len(samples) > 0 else [blend_mean], 90)), 3),
            "prob_over":       round(prob_over, 4),
            "prob_under":      round(prob_under, 4),
            "edge":            round(edge, 3),
            "opp_factor":      round(opp_factor, 3),
            "loc_factor":      round(loc_factor, 3),
            "bayes_mean":      round(bayes_mean, 3),
            "mc_mean":         round(mc_mean if len(samples) > 0 else bayes_mean, 3),
            "n_obs":           len(obs),
            "recommendation":  recommendation,
            "model_version":   "v1.0-bayesian-markov-mc",
            "created_at":      datetime.utcnow().isoformat(),
        }

        return result

    def predict_all_props(
        self,
        player: str,
        lines: dict,        # {'shots': 3.5, 'goals': 0.5, ...}
        opponent: str = "UNK",
        is_home: bool = True,
        season: str = "20242025",
        **kwargs,
    ) -> list:
        """Predict all available props for a player in one call."""
        results = []
        for prop, line in lines.items():
            try:
                r = self.predict(
                    player=player,
                    prop_type=prop,
                    line=line,
                    opponent=opponent,
                    is_home=is_home,
                    season=season,
                    **kwargs,
                )
                results.append(r)
            except Exception as e:
                logger.error("Failed predicting %s %s: %s", player, prop, e)
        return results

    # ──────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────

    def _estimate_toi_fraction(self, season_stats: dict) -> float:
        """Estimate what fraction of situation time this player is on ice."""
        # Rough: average NHL team has ~4 forward lines, 3 D pairs
        # Assume each line plays ~25% of 5v5 time
        # Use season TOI as proxy if available
        toi_all = season_stats.get("toi_all", 17.0)
        # Fraction of 60 min game that the player is on ice
        return min(toi_all / 60.0, 0.95)

    def _build_all_prop_means(self, season_stats: dict, game_logs: pd.DataFrame) -> dict:
        """Build mean dict for all props from season + recent logs."""
        means = {}
        for prop, col in PROP_COL_MAP.items():
            # Prefer recent game log mean
            if not game_logs.empty and col in game_logs.columns:
                vals = game_logs[col].dropna().tail(20).values
                if len(vals) > 0:
                    means[prop] = float(np.mean(vals))
                    continue
            # Fallback: season stats (convert p60 to per game)
            p60_key = f"{col}_all"
            p60 = season_stats.get(p60_key, 0)
            toi = season_stats.get("toi_all", 17.0)
            means[prop] = p60 / 60 * toi if prop != "toi" else toi
        return means

    def _build_all_prop_stds(self, game_logs: pd.DataFrame) -> dict:
        """Build std dict for all props from game logs."""
        stds = {}
        defaults = {
            "shots": 1.8, "goals": 0.55, "assists": 0.65,
            "points": 0.90, "toi": 3.5, "hits": 1.5, "blocks": 1.2,
        }
        for prop, col in PROP_COL_MAP.items():
            if not game_logs.empty and col in game_logs.columns:
                vals = game_logs[col].dropna().tail(20).values
                if len(vals) >= 3:
                    stds[prop] = max(float(np.std(vals)), 0.1)
                    continue
            stds[prop] = defaults.get(prop, 1.0)
        return stds

    def _recommend(
        self,
        prob_over: float,
        prob_under: float,
        edge: float,
        prop_type: str,
    ) -> str:
        """Generate a simple betting recommendation."""
        threshold = 0.55   # minimum probability to recommend
        if prob_over >= threshold and edge > 0:
            confidence = "HIGH" if prob_over >= 0.62 else "MEDIUM"
            return f"OVER ({confidence}) | prob={prob_over:.1%} | edge={edge:+.2f}"
        elif prob_under >= threshold and edge < 0:
            confidence = "HIGH" if prob_under >= 0.62 else "MEDIUM"
            return f"UNDER ({confidence}) | prob={prob_under:.1%} | edge={edge:+.2f}"
        else:
            return f"NO BET | prob_over={prob_over:.1%} | edge={edge:+.2f}"


# ──────────────────────────────────────────────────────────────────────────────
# Convenience: slate-level batch predictions
# ──────────────────────────────────────────────────────────────────────────────

def predict_slate(
    slate: list,    # [{'player': ..., 'prop': ..., 'line': ..., 'opponent': ..., 'is_home': ...}]
    db=None,
    season: str = "20242025",
    n_sim: int = 50_000,
) -> pd.DataFrame:
    """
    Predict an entire slate of props.

    Parameters
    ----------
    slate : list of dicts with keys: player, prop, line, opponent, is_home
    db    : Database instance
    season: season string

    Returns
    -------
    DataFrame with all predictions sorted by edge (largest first)
    """
    predictor = PropPredictor(db=db, n_sim=n_sim)
    results   = []

    for entry in slate:
        try:
            r = predictor.predict(
                player    = entry["player"],
                prop_type = entry["prop"],
                line      = entry["line"],
                opponent  = entry.get("opponent", "UNK"),
                is_home   = entry.get("is_home", True),
                season    = season,
            )
            results.append(r)
        except Exception as e:
            logger.error("Slate prediction failed for %s: %s", entry, e)

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df.sort_values("prob_over", ascending=False)
    return df
