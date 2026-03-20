"""
Monte Carlo simulation engine for NHL prop predictions.

Combines:
  1. Bayesian posterior distributions (player rate uncertainty)
  2. Markov game-state paths (situational TOI)
  3. Correlated stat generation (shots drive goals/points)
  4. Opponent and home/away adjustments

Produces full joint posterior predictive distributions for all props.
"""

import logging
from typing import Optional

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Correlation structure between props
# ──────────────────────────────────────────────────────────────────────────────

# Empirical Pearson correlations between per-game props (from NHL data)
PROP_CORRELATIONS = {
    # (prop_a, prop_b): correlation
    ("shots",   "points"): 0.42,
    ("shots",   "goals"):  0.31,
    ("shots",   "assists"): 0.25,
    ("goals",   "points"): 0.78,
    ("assists", "points"): 0.82,
    ("goals",   "assists"): 0.18,
    ("toi",     "shots"):  0.65,
    ("toi",     "hits"):   0.55,
    ("toi",     "blocks"): 0.60,
    ("hits",    "blocks"): 0.20,
}

ALL_PROPS = ["shots", "goals", "assists", "points", "toi", "hits", "blocks"]


def build_correlation_matrix(props: list = None) -> np.ndarray:
    """Build correlation matrix for a set of props."""
    props = props or ALL_PROPS
    n = len(props)
    C = np.eye(n)
    idx = {p: i for i, p in enumerate(props)}
    for (a, b), r in PROP_CORRELATIONS.items():
        if a in idx and b in idx:
            C[idx[a], idx[b]] = r
            C[idx[b], idx[a]] = r
    # Ensure PSD via nearest PSD
    eigvals, eigvecs = np.linalg.eigh(C)
    eigvals = np.maximum(eigvals, 1e-6)
    C = eigvecs @ np.diag(eigvals) @ eigvecs.T
    # Re-normalize diagonal to 1
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    return C


# ──────────────────────────────────────────────────────────────────────────────
# Core Monte Carlo engine
# ──────────────────────────────────────────────────────────────────────────────

class MonteCarloEngine:
    """
    Full Monte Carlo simulation for all prop types simultaneously.

    Steps per simulation:
    1. Draw player rate λ from Bayesian posterior (Poisson-Gamma)
    2. Draw game-state path from Markov simulator (TOI distribution)
    3. Compute correlated stat vector using Cholesky decomposition
    4. Apply opponent strength adjustment
    5. Apply home/away factor
    """

    def __init__(
        self,
        n_sim: int = 50_000,
        seed: Optional[int] = 42,
    ):
        self.n_sim = n_sim
        self.rng   = np.random.default_rng(seed)
        self.corr_matrix = build_correlation_matrix()

    def simulate(
        self,
        player_means: dict,          # {'shots': 3.2, 'goals': 0.35, ...}
        player_stds:  dict,          # {'shots': 1.5, 'goals': 0.60, ...}
        toi_dist: Optional[np.ndarray] = None,   # simulated TOI array
        opp_adjustment: float = 1.0,             # opponent strength multiplier
        home_away_factor: float = 1.0,           # 1.02 home, 0.98 away
    ) -> dict:
        """
        Simulate all props jointly.

        Returns dict of prop → samples array (length n_sim).
        """
        props   = ALL_PROPS
        n_props = len(props)
        means   = np.array([player_means.get(p, 1.0) for p in props])
        stds    = np.array([player_stds.get(p, 0.5) for p in props])

        # Ensure positive
        means = np.maximum(means, 0.01)
        stds  = np.maximum(stds, 0.01)

        # Step 1: Draw correlated normal variates
        L = np.linalg.cholesky(self.corr_matrix)
        Z = self.rng.standard_normal((n_props, self.n_sim))
        Z_corr = L @ Z   # (n_props, n_sim)

        # Step 2: Convert to Gamma-distributed rates via normal copula
        # (approximate: use log-normal for positive counts)
        sigma_log = np.sqrt(np.log(1 + (stds / means)**2))
        mu_log    = np.log(means) - 0.5 * sigma_log**2

        raw_samples = np.exp(
            mu_log[:, None] + sigma_log[:, None] * Z_corr
        )  # (n_props, n_sim)

        # Step 3: Apply TOI scaling (if provided)
        if toi_dist is not None:
            toi_idx = props.index("toi")
            # Use simulated TOI distribution for toi prop
            toi_samples = toi_dist[:self.n_sim] if len(toi_dist) >= self.n_sim else \
                          np.resize(toi_dist, self.n_sim)
            raw_samples[toi_idx] = toi_samples
            # Scale shot/hit/block props by TOI ratio
            toi_mean = float(np.mean(toi_samples))
            expected_toi = player_means.get("toi", toi_mean)
            if expected_toi > 0:
                toi_scale = toi_samples / expected_toi
                for stat in ["shots", "goals", "assists", "points", "hits", "blocks"]:
                    idx = props.index(stat)
                    raw_samples[idx] *= toi_scale

        # Step 4: Apply adjustments
        adj = opp_adjustment * home_away_factor
        for i, p in enumerate(props):
            if p != "toi":
                raw_samples[i] *= adj

        # Step 5: Discretize counts (shots, goals, etc. must be integers)
        count_props = ["shots", "goals", "assists", "points", "hits", "blocks"]
        results = {}
        for i, p in enumerate(props):
            samps = raw_samples[i]
            if p in count_props:
                # Poisson draw using continuous rate as λ
                samps = self.rng.poisson(np.maximum(samps, 0)).astype(float)
            results[p] = samps

        # Ensure consistency: points = goals + assists (rough)
        if "goals" in results and "assists" in results:
            results["points"] = results["goals"] + results["assists"]

        return results

    def summarize(self, samples: np.ndarray) -> dict:
        """Compute summary statistics from a samples array."""
        return {
            "mean":   float(np.mean(samples)),
            "std":    float(np.std(samples)),
            "median": float(np.median(samples)),
            "p10":    float(np.percentile(samples, 10)),
            "p25":    float(np.percentile(samples, 25)),
            "p75":    float(np.percentile(samples, 75)),
            "p90":    float(np.percentile(samples, 90)),
        }

    def prob_over(self, samples: np.ndarray, line: float) -> float:
        return float(np.mean(samples > line))

    def prob_under(self, samples: np.ndarray, line: float) -> float:
        return float(np.mean(samples < line))

    def prob_exact(self, samples: np.ndarray, value: float) -> float:
        return float(np.mean(samples == int(value)))


# ──────────────────────────────────────────────────────────────────────────────
# Opponent strength model
# ──────────────────────────────────────────────────────────────────────────────

class OpponentAdjuster:
    """
    Adjusts player prop expectations based on opponent defensive quality.

    Uses opponent's:
      - SA/60 allowed (for shots props)
      - Goals against/60 (for goals/points)
      - xGA/60 (for advanced chance quality)
      - Hits/60 (for hits props — softer teams give more hits)
    """

    # League average defensive stats (2024-25 NST approximate)
    LEAGUE_AVG = {
        "sa_p60":   29.5,   # shots against per 60
        "ga_p60":    2.55,   # goals against per 60
        "xga_p60":   2.45,
        "hdca_p60":  5.8,
        "scaa_p60": 14.0,
    }

    PROP_DEF_STAT = {
        "shots":   "sa_p60",
        "goals":   "ga_p60",
        "assists": "ga_p60",
        "points":  "ga_p60",
        "hits":    "sa_p60",   # proxy
        "blocks":  "sa_p60",
        "toi":     None,        # TOI not opponent-adjusted
    }

    def __init__(self, opponent_stats: dict):
        """
        opponent_stats: dict with opponent's defensive rates, e.g.:
          {'sa_p60': 31.2, 'ga_p60': 2.8, ...}
        """
        self.opp_stats = opponent_stats

    def adjustment_factor(self, prop_type: str) -> float:
        """
        Returns a multiplier: >1.0 means favourable matchup, <1.0 unfavourable.
        Factor = opponent_allowed / league_avg
        """
        def_stat = self.PROP_DEF_STAT.get(prop_type)
        if def_stat is None:
            return 1.0
        opp_val  = self.opp_stats.get(def_stat)
        if opp_val is None:
            return 1.0
        league   = self.LEAGUE_AVG.get(def_stat, 1.0)
        return opp_val / league if league > 0 else 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Home/away factor
# ──────────────────────────────────────────────────────────────────────────────

# NHL empirical: ~2-3% home advantage in shot generation
HOME_FACTOR = 1.025
AWAY_FACTOR = 0.975


def location_factor(is_home: bool) -> float:
    return HOME_FACTOR if is_home else AWAY_FACTOR
