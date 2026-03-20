"""
Backtesting framework for prop model evaluation.

Walk-forward backtesting:
  - For each historical game, predict props using only data available BEFORE that game
  - Compare predictions against actual outcomes
  - Compute accuracy, calibration, ROI at various probability thresholds
  - Kelly criterion analysis for optimal bet sizing

Metrics:
  - Accuracy (% correct direction)
  - Brier score (probability calibration)
  - Log score
  - MAE / RMSE (mean / absolute prediction error)
  - ROI at multiple probability thresholds (-110 juice standard)
  - Kelly fraction
  - Calibration curves
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# Standard -110 juice → implied probability
JUICE_FACTOR = 110 / 210  # ≈ 0.5238 — break-even win rate at -110


# ──────────────────────────────────────────────────────────────────────────────
# Walk-forward backtester
# ──────────────────────────────────────────────────────────────────────────────

class Backtester:
    """
    Walk-forward backtester for NHL prop models.

    Iterates through historical game logs chronologically.
    For each game G, trains on all games before G, predicts G.
    """

    def __init__(
        self,
        predictor,               # PropPredictor instance
        db,                      # Database instance
        min_games_history: int = 15,
        season: str = "20242025",
    ):
        self.predictor          = predictor
        self.db                 = db
        self.min_games_history  = min_games_history
        self.season             = season

    def run(
        self,
        players: Optional[list] = None,
        prop_types: Optional[list] = None,
        lines: Optional[dict] = None,
    ) -> pd.DataFrame:
        """
        Run full walk-forward backtest.

        Parameters
        ----------
        players    : list of player names (None = all in DB)
        prop_types : list of prop types to test
        lines      : dict of {prop_type: line} — use if no market lines available

        Returns
        -------
        DataFrame of backtest results, one row per prediction
        """
        from props.prop_engine import PROP_COL_MAP

        players    = players    or self.db.get_all_players(self.season)
        prop_types = prop_types or ["shots", "goals", "assists", "points", "hits", "blocks"]
        lines      = lines      or {"shots": 3.5, "goals": 0.5, "assists": 0.5,
                                    "points": 0.5, "hits": 2.5, "blocks": 1.5}

        all_results = []

        for player in players:
            logs = self.db.get_game_logs(player=player, season=self.season)
            if logs.empty or len(logs) < self.min_games_history + 1:
                continue

            logs = logs.sort_values("game_date").reset_index(drop=True)

            for i in range(self.min_games_history, len(logs)):
                game = logs.iloc[i]
                history = logs.iloc[:i]

                for prop_type in prop_types:
                    col = PROP_COL_MAP.get(prop_type)
                    if col is None or col not in game.index:
                        continue
                    actual = game[col]
                    if pd.isna(actual):
                        continue

                    line = lines.get(prop_type, actual)

                    try:
                        # Predict using only pre-game data
                        pred = self._predict_at_game(
                            player=player,
                            prop_type=prop_type,
                            line=line,
                            history=history,
                            game=game,
                        )
                    except Exception as e:
                        logger.debug("Backtest prediction failed: %s", e)
                        continue

                    correct = (
                        (pred["prob_over"] > 0.5 and actual > line) or
                        (pred["prob_over"] < 0.5 and actual < line)
                    )

                    bet_dir = "over" if pred["prob_over"] >= 0.5 else "under"

                    all_results.append({
                        "player":         player,
                        "game_date":      game.get("game_date", ""),
                        "opponent":       game.get("opponent", "UNK"),
                        "prop_type":      prop_type,
                        "line":           line,
                        "predicted_mean": pred["predicted_mean"],
                        "actual_value":   float(actual),
                        "prob_over":      pred["prob_over"],
                        "prob_under":     pred["prob_under"],
                        "edge":           pred["edge"],
                        "bet_direction":  bet_dir,
                        "correct":        correct,
                        "error":          abs(pred["predicted_mean"] - float(actual)),
                        "signed_error":   pred["predicted_mean"] - float(actual),
                        "season":         self.season,
                        "model_version":  pred.get("model_version", "v1.0"),
                    })

        return pd.DataFrame(all_results)

    def _predict_at_game(
        self,
        player: str,
        prop_type: str,
        line: float,
        history: pd.DataFrame,
        game: pd.Series,
    ) -> dict:
        """Make a prediction using only pre-game history."""
        from models.bayesian import build_bayesian_model
        from props.prop_engine import PROP_COL_MAP
        import numpy as np

        col = PROP_COL_MAP[prop_type]
        obs = history[col].dropna().values if col in history.columns else np.array([])

        # Season mean = mean of all history available
        season_mean = float(np.mean(obs)) if len(obs) > 0 else None

        model = build_bayesian_model(prop_type, obs, season_mean)

        # Apply opponent and home/away adjustments
        opp_factor = 1.0  # simplified — no live DB lookup in backtest
        loc_factor = 1.0
        if "home_away" in game.index:
            loc_factor = 1.025 if str(game["home_away"]).upper() == "H" else 0.975

        adj_mean = model.posterior_mean * opp_factor * loc_factor
        adj_std  = model.posterior_std

        samples = model.sample(10_000) * opp_factor * loc_factor
        prob_over = float(np.mean(samples > line))

        return {
            "predicted_mean": round(adj_mean, 3),
            "predicted_std":  round(adj_std, 3),
            "prob_over":      round(prob_over, 4),
            "prob_under":     round(1 - prob_over, 4),
            "edge":           round(adj_mean - line, 3),
            "model_version":  "v1.0-bayesian",
        }


# ──────────────────────────────────────────────────────────────────────────────
# Backtest evaluator — computes all metrics from results DataFrame
# ──────────────────────────────────────────────────────────────────────────────

class BacktestEvaluator:
    """
    Computes comprehensive evaluation metrics from backtest results.
    """

    def __init__(self, results: pd.DataFrame):
        self.df = results.copy()

    def summary(self) -> pd.DataFrame:
        """Per-prop-type summary of all metrics."""
        rows = []
        for prop in self.df["prop_type"].unique():
            sub = self.df[self.df["prop_type"] == prop]
            rows.append({
                "prop_type":    prop,
                **self._compute_metrics(sub),
            })
        return pd.DataFrame(rows).set_index("prop_type")

    def _compute_metrics(self, df: pd.DataFrame) -> dict:
        n = len(df)
        if n == 0:
            return {}

        probs  = df["prob_over"].values
        actual = df["actual_value"].values
        lines  = df["line"].values
        errors = df["error"].values
        signed = df["signed_error"].values

        # Direction accuracy
        accuracy = float(df["correct"].mean())

        # Brier score — calibration of binary probability
        outcomes = (actual > lines).astype(float)
        brier    = float(np.mean((probs - outcomes)**2))

        # Log score
        eps = 1e-6
        p   = np.clip(probs, eps, 1 - eps)
        log_score = float(np.mean(
            outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)
        ))

        # MAE / RMSE / Bias
        mae  = float(np.mean(errors))
        rmse = float(np.sqrt(np.mean(errors**2)))
        bias = float(np.mean(signed))

        # ROI simulation at multiple thresholds (assuming -110 juice)
        roi_results = self._roi_at_thresholds(df)

        # Kelly analysis
        kelly = self._kelly_analysis(df)

        # Calibration
        cal = self._calibration(df)

        return {
            "n_bets":        n,
            "accuracy":      round(accuracy, 4),
            "brier_score":   round(brier, 4),
            "log_score":     round(log_score, 4),
            "mae":           round(mae, 4),
            "rmse":          round(rmse, 4),
            "bias":          round(bias, 4),
            **{f"roi_p{int(t*100)}": v for t, v in roi_results.items()},
            "kelly_mean":    round(kelly["mean_fraction"], 4),
            "cal_max_error": round(cal["max_error"], 4),
            "cal_mean_error": round(cal["mean_error"], 4),
        }

    def _roi_at_thresholds(self, df: pd.DataFrame) -> dict:
        """
        Compute ROI at different min-probability thresholds.
        Assumes standard -110 juice: win $100 on $110 bet, lose $110.
        """
        thresholds = [0.50, 0.53, 0.55, 0.57, 0.60, 0.62, 0.65]
        results    = {}

        for t in thresholds:
            # Bet OVER when prob_over >= t, UNDER when prob_under >= t
            over_bets  = df[df["prob_over"]  >= t]
            under_bets = df[df["prob_under"] >= t]
            bets = pd.concat([
                over_bets.assign(_dir="over"),
                under_bets.assign(_dir="under"),
            ])

            if len(bets) == 0:
                results[t] = 0.0
                continue

            n     = len(bets)
            wins  = 0
            for _, row in bets.iterrows():
                hit = (
                    (row["_dir"] == "over"  and row["actual_value"] > row["line"]) or
                    (row["_dir"] == "under" and row["actual_value"] < row["line"])
                )
                if hit:
                    wins += 1

            # ROI = (wins * 100 - losses * 110) / (n * 110)
            losses = n - wins
            profit = wins * 100 - losses * 110
            roi    = profit / (n * 110)
            results[t] = round(roi, 4)

        return results

    def _kelly_analysis(self, df: pd.DataFrame) -> dict:
        """
        Compute Kelly criterion fractions.
        f* = (p * b - q) / b  where b = 100/110 for -110 juice
        """
        b = 100 / 110   # decimal odds net profit per unit
        p = df["prob_over"].values
        q = 1 - p
        kelly_over  = (p * b - q) / b
        kelly_over  = np.maximum(kelly_over, 0)   # never negative

        p_u = df["prob_under"].values
        q_u = 1 - p_u
        kelly_under = (p_u * b - q_u) / b
        kelly_under = np.maximum(kelly_under, 0)

        kelly_all = np.concatenate([kelly_over, kelly_under])
        return {
            "mean_fraction": float(np.mean(kelly_all)),
            "max_fraction":  float(np.max(kelly_all)),
            "median":        float(np.median(kelly_all)),
        }

    def _calibration(self, df: pd.DataFrame, n_bins: int = 10) -> dict:
        """
        Probability calibration: predicted prob vs actual frequency.
        """
        probs   = df["prob_over"].values
        actual  = (df["actual_value"].values > df["line"].values).astype(float)

        bins       = np.linspace(0, 1, n_bins + 1)
        bin_idx    = np.digitize(probs, bins, right=True)
        errors     = []
        cal_data   = []

        for b in range(1, n_bins + 1):
            mask = bin_idx == b
            if mask.sum() == 0:
                continue
            pred_prob = float(np.mean(probs[mask]))
            act_freq  = float(np.mean(actual[mask]))
            err       = abs(pred_prob - act_freq)
            errors.append(err)
            cal_data.append({"bin_center": pred_prob, "actual_freq": act_freq, "error": err, "n": int(mask.sum())})

        return {
            "max_error":  max(errors) if errors else 0.0,
            "mean_error": np.mean(errors) if errors else 0.0,
            "bins":       cal_data,
        }

    def calibration_plot_data(self) -> pd.DataFrame:
        """Return calibration data suitable for plotting."""
        rows = []
        for prop in self.df["prop_type"].unique():
            sub = self.df[self.df["prop_type"] == prop]
            cal = self._calibration(sub)
            for b in cal["bins"]:
                rows.append({"prop_type": prop, **b})
        return pd.DataFrame(rows)

    def best_bets(self, min_prob: float = 0.58, max_kelly: float = 0.05) -> pd.DataFrame:
        """Filter for highest-confidence historical bets."""
        df = self.df.copy()
        over  = df[df["prob_over"]  >= min_prob].assign(direction="over",  prob=df["prob_over"])
        under = df[df["prob_under"] >= min_prob].assign(direction="under", prob=df["prob_under"])
        best  = pd.concat([over, under]).sort_values("prob", ascending=False)
        return best[["player", "game_date", "prop_type", "line", "predicted_mean",
                     "actual_value", "direction", "prob", "correct", "edge"]]
