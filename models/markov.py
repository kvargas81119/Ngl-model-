"""
Markov Chain game-state model for NHL prop prediction.

Models the stochastic evolution of game state (score differential, period,
time remaining) and estimates the expected stat accumulation under each
game-state path.

Key insight: player behaviour changes with game state —
  - Trailing teams pull goalie, shoot more late
  - Leading teams play conservative, reduce shots
  - PP/PK opportunities change shot distributions
  - TOI allocation changes dramatically with score
"""

import logging
from typing import Optional

import numpy as np
from scipy.linalg import expm

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Game-state definitions
# ──────────────────────────────────────────────────────────────────────────────

# Score differential states: -4, -3, -2, -1, 0, +1, +2, +3, +4
# (capped at ±4 for tractability)
SCORE_STATES = list(range(-4, 5))   # -4 .. +4
N_SCORE_STATES = len(SCORE_STATES)
SCORE_IDX = {s: i for i, s in enumerate(SCORE_STATES)}

# Periods: 1, 2, 3, OT
PERIODS = [1, 2, 3, 4]
PERIOD_MINUTES = {1: 20, 2: 20, 3: 20, 4: 5}

# Situation probabilities per period/score-state (empirical NHL averages)
# PP probability per 20 min: ~3.5 PP opportunities per team
PP_RATE_PER_MIN = 3.5 / 20 / 2   # per minute per team

# League average scoring rates (goals per 60 min, per team)
GOAL_RATES = {
    "5v5":    2.55,
    "5v4":    6.80,   # PP
    "4v5":    6.80,   # opponent's PP
    "other":  2.00,
}


# ──────────────────────────────────────────────────────────────────────────────
# Continuous-time Markov Chain (CTMC) for score evolution
# ──────────────────────────────────────────────────────────────────────────────

def build_ctmc_generator(
    home_rate: float = 2.55 / 60,
    away_rate: float = 2.55 / 60,
) -> np.ndarray:
    """
    Build Q (generator) matrix for the score-differential CTMC.
    States: score differential d ∈ {-4,...,4}, capped.

    Transition rates:
      d → d+1 : home scores (rate = home_rate per second)
      d → d-1 : away scores (rate = away_rate per second)
    """
    n = N_SCORE_STATES
    Q = np.zeros((n, n))

    for i, d in enumerate(SCORE_STATES):
        # Home scores: d → d+1
        if d < 4:
            Q[i, i + 1] = home_rate
        # Away scores: d → d-1
        if d > -4:
            Q[i, i - 1] = away_rate
        Q[i, i] = -Q[i, :].sum()

    return Q


def ctmc_transition_matrix(Q: np.ndarray, t: float) -> np.ndarray:
    """P(t) = exp(Q*t) — probability transition matrix over t minutes."""
    return expm(Q * t)


# ──────────────────────────────────────────────────────────────────────────────
# Game-state simulator
# ──────────────────────────────────────────────────────────────────────────────

class GameStateSimulator:
    """
    Monte Carlo simulator for NHL game state evolution.
    Tracks score differential over time and computes:
      - Expected TOI in each situation per player
      - Expected shots/hits/blocks given game-state path
    """

    def __init__(
        self,
        home_goal_rate: float = 2.55,    # per 60 min
        away_goal_rate: float = 2.55,
        home_pp_rate:   float = 3.5,     # PP opportunities per 60 min
        away_pp_rate:   float = 3.5,
    ):
        self.home_goal_rate = home_goal_rate / 60  # per minute
        self.away_goal_rate = away_goal_rate / 60
        self.home_pp_rate   = home_pp_rate / 60
        self.away_pp_rate   = away_pp_rate / 60

    def simulate_game(
        self,
        n_sim: int = 10_000,
        starting_score: int = 0,
        starting_period: int = 1,
        starting_time: float = 0.0,     # minutes elapsed in current period
    ) -> dict:
        """
        Simulate n_sim games using discrete-time approximation.
        Returns distribution of outcomes relevant to prop modeling.

        Returns dict with:
          toi_5v5_dist     : array of simulated 5v5 TOI
          toi_pp_dist      : array of simulated PP TOI (per player usage rate)
          score_final_dist : array of final score differentials
          trailing_time    : array of minutes spent trailing
          leading_time     : array of minutes spent leading
        """
        dt = 0.1  # 6-second ticks
        total_mins = (
            sum(PERIOD_MINUTES[p] for p in PERIODS if p >= starting_period)
            - starting_time
        )
        steps = int(total_mins / dt)

        scores     = np.full(n_sim, starting_score, dtype=float)
        toi_5v5    = np.zeros(n_sim)
        toi_pp     = np.zeros(n_sim)   # home team PP
        toi_pk     = np.zeros(n_sim)   # home team PK
        trailing_t = np.zeros(n_sim)
        leading_t  = np.zeros(n_sim)
        tied_t     = np.zeros(n_sim)

        pp_remaining = np.zeros(n_sim)  # minutes of PP left

        for _ in range(steps):
            # PP events
            new_home_pp = np.random.poisson(self.home_pp_rate * dt, n_sim) > 0
            new_away_pp = np.random.poisson(self.away_pp_rate * dt, n_sim) > 0

            # Simple PP state: each PP lasts ~2 minutes
            pp_remaining = np.maximum(pp_remaining - dt, 0)
            pp_remaining[new_home_pp] = 2.0

            in_pp = pp_remaining > 0   # home team on PP

            # Goal scoring
            home_rate = np.where(in_pp, GOAL_RATES["5v4"] / 60, self.home_goal_rate)
            away_rate = np.where(in_pp, GOAL_RATES["4v5"] / 60, self.away_goal_rate)

            home_goal = np.random.poisson(home_rate * dt) > 0
            away_goal = np.random.poisson(away_rate * dt) > 0

            scores += home_goal.astype(float)
            scores -= away_goal.astype(float)
            scores = np.clip(scores, -4, 4)

            # TOI accumulation
            toi_pp  += (in_pp * dt)
            toi_5v5 += (~in_pp * dt)
            toi_pk  += (new_away_pp * dt)   # rough

            trailing_t += (scores < 0).astype(float) * dt
            leading_t  += (scores > 0).astype(float) * dt
            tied_t     += (scores == 0).astype(float) * dt

        return {
            "score_final":    scores,
            "toi_5v5":        toi_5v5,
            "toi_pp":         toi_pp,
            "toi_pk":         toi_pk,
            "trailing_time":  trailing_t,
            "leading_time":   leading_t,
            "tied_time":      tied_t,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Markov-adjusted stat estimator
# ──────────────────────────────────────────────────────────────────────────────

class MarkovStatEstimator:
    """
    Uses game-state simulation to weight player stat rates by situation
    and produce a distribution of expected stats for a single game.

    The key idea:
      1. Simulate game-state paths (score, situation over time)
      2. For each path, compute expected stats = rate × time_in_situation
      3. Aggregate across paths for predictive distribution
    """

    def __init__(
        self,
        player_rates: dict,       # {'shots_5v5_p60': x, 'shots_pp_p60': y, ...}
        home_goal_rate: float = 2.55,
        away_goal_rate: float = 2.55,
        toi_fraction: float = 0.85,   # fraction of situation time player is on ice
        n_sim: int = 10_000,
    ):
        self.player_rates  = player_rates
        self.toi_fraction  = toi_fraction
        self.n_sim         = n_sim
        self.sim           = GameStateSimulator(home_goal_rate, away_goal_rate)

    def estimate(self, stat: str) -> dict:
        """
        Estimate a full distribution for `stat` over one game.
        stat: 'shots', 'goals', 'assists', 'hits', 'blocks', 'toi', 'points'
        """
        sims = self.sim.simulate_game(n_sim=self.n_sim)

        rate_5v5 = self.player_rates.get(f"{stat}_5v5_p60", 0.0) / 60
        rate_pp  = self.player_rates.get(f"{stat}_5v4_p60", 0.0) / 60
        rate_pk  = self.player_rates.get(f"{stat}_4v5_p60", 0.0) / 60
        rate_all = self.player_rates.get(f"{stat}_all_p60", 0.0) / 60

        # Use all-sit rate as fallback
        if rate_5v5 == 0 and rate_all > 0:
            rate_5v5 = rate_all * 0.75
        if rate_pp == 0 and rate_all > 0:
            rate_pp = rate_all * 1.8   # PP boost

        toi_5v5 = sims["toi_5v5"] * self.toi_fraction
        toi_pp  = sims["toi_pp"]  * self.toi_fraction
        toi_pk  = sims["toi_pk"]  * self.toi_fraction

        if stat == "toi":
            expected = (toi_5v5 + toi_pp + toi_pk) * 60  # back to minutes
        else:
            expected = (
                np.random.poisson(rate_5v5 * toi_5v5 * 60, self.n_sim).astype(float)
                + np.random.poisson(rate_pp  * toi_pp  * 60, self.n_sim).astype(float)
                + np.random.poisson(rate_pk  * toi_pk  * 60, self.n_sim).astype(float)
            )

        return {
            "mean":    float(np.mean(expected)),
            "std":     float(np.std(expected)),
            "p10":     float(np.percentile(expected, 10)),
            "p25":     float(np.percentile(expected, 25)),
            "p50":     float(np.percentile(expected, 50)),
            "p75":     float(np.percentile(expected, 75)),
            "p90":     float(np.percentile(expected, 90)),
            "samples": expected,
        }

    def prob_over(self, stat: str, line: float) -> float:
        result = self.estimate(stat)
        return float(np.mean(result["samples"] > line))

    def prob_under(self, stat: str, line: float) -> float:
        return 1.0 - self.prob_over(stat, line)
