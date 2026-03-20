"""
Bayesian models for prop prediction.

Uses conjugate priors for fast, exact inference:
  - Shots/Hits/Blocks → Poisson-Gamma (negative binomial posterior predictive)
  - Goals/Assists/Points → Beta-Binomial (given shot attempts as trials)
  - TOI → Normal-Normal conjugate

Also provides a full Bayesian updating loop that incorporates:
  - Season priors from NST aggregate stats
  - Per-game likelihood updates
  - Posterior predictive distributions
"""

import logging
from typing import Optional

import numpy as np
from scipy import stats
from scipy.special import gammaln

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Poisson-Gamma conjugate (for count props: shots, hits, blocks)
# ──────────────────────────────────────────────────────────────────────────────

class PoissonGammaModel:
    """
    Bayesian Poisson rate model with Gamma prior.
    λ ~ Gamma(alpha, beta)    [rate per game]
    X | λ ~ Poisson(λ)

    Posterior: λ | X ~ Gamma(alpha + sum(X), beta + n)
    Posterior predictive: X_new ~ NegativeBinomial
    """

    def __init__(self, alpha_prior: float = 2.0, beta_prior: float = 1.0):
        """
        alpha_prior, beta_prior: prior Gamma parameters.
        Default: alpha=2, beta=1 → prior mean = 2 events/game (broad).
        """
        self.alpha_prior = alpha_prior
        self.beta_prior  = beta_prior
        self._alpha_post = alpha_prior
        self._beta_post  = beta_prior

    def set_prior_from_season(self, season_mean: float, season_n: float = 10.0):
        """
        Initialise prior from season-level stats.
        Mean of Gamma = alpha/beta → set alpha/beta to encode season mean
        with effective sample size season_n.
        """
        self.alpha_prior = season_mean * season_n
        self.beta_prior  = season_n
        self._alpha_post = self.alpha_prior
        self._beta_post  = self.beta_prior

    def update(self, observations: np.ndarray) -> "PoissonGammaModel":
        """Update posterior with a vector of observed counts."""
        obs = np.asarray(observations, dtype=float)
        obs = obs[~np.isnan(obs)]
        self._alpha_post = self.alpha_prior + obs.sum()
        self._beta_post  = self.beta_prior  + len(obs)
        return self

    @property
    def posterior_mean(self) -> float:
        return self._alpha_post / self._beta_post

    @property
    def posterior_std(self) -> float:
        return np.sqrt(self._alpha_post / self._beta_post**2)

    def posterior_predictive_pmf(self, k: int) -> float:
        """P(X_new = k) under negative binomial posterior predictive."""
        r = self._alpha_post
        p = self._beta_post / (self._beta_post + 1)
        return stats.nbinom.pmf(k, r, p)

    def prob_over(self, line: float) -> float:
        """P(X_new > line) — for over/under props."""
        r = self._alpha_post
        p = self._beta_post / (self._beta_post + 1)
        return 1 - stats.nbinom.cdf(int(np.floor(line)), r, p)

    def prob_under(self, line: float) -> float:
        return 1 - self.prob_over(line)

    def sample(self, n: int = 10_000) -> np.ndarray:
        """Draw n samples from posterior predictive."""
        r = self._alpha_post
        p = self._beta_post / (self._beta_post + 1)
        return stats.nbinom.rvs(r, p, size=n)

    def credible_interval(self, ci: float = 0.90) -> tuple:
        r = self._alpha_post
        p = self._beta_post / (self._beta_post + 1)
        lo = (1 - ci) / 2
        hi = 1 - lo
        return (stats.nbinom.ppf(lo, r, p), stats.nbinom.ppf(hi, r, p))


# ──────────────────────────────────────────────────────────────────────────────
# Beta-Binomial conjugate (for rate props: shooting %, point-per-game given shots)
# ──────────────────────────────────────────────────────────────────────────────

class BetaBinomialModel:
    """
    Bayesian model for binary outcomes (success / attempt).
    θ ~ Beta(alpha, beta)
    X | θ, n ~ Binomial(n, θ)

    Posterior: θ | X ~ Beta(alpha + successes, beta + failures)
    Posterior predictive for X_new | n_trials: Beta-Binomial
    """

    def __init__(self, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.alpha_prior = alpha_prior
        self.beta_prior  = beta_prior
        self._alpha_post = alpha_prior
        self._beta_post  = beta_prior

    def set_prior_from_rate(self, rate: float, n: float = 50.0):
        """Encode a known population rate with effective sample n."""
        self.alpha_prior = rate * n
        self.beta_prior  = (1 - rate) * n
        self._alpha_post = self.alpha_prior
        self._beta_post  = self.beta_prior

    def update(self, successes: np.ndarray, trials: np.ndarray) -> "BetaBinomialModel":
        s = np.asarray(successes, dtype=float)
        t = np.asarray(trials, dtype=float)
        mask = ~(np.isnan(s) | np.isnan(t))
        s, t = s[mask], t[mask]
        self._alpha_post = self.alpha_prior + s.sum()
        self._beta_post  = self.beta_prior  + (t - s).sum()
        return self

    @property
    def posterior_mean(self) -> float:
        return self._alpha_post / (self._alpha_post + self._beta_post)

    @property
    def posterior_std(self) -> float:
        a, b = self._alpha_post, self._beta_post
        return np.sqrt(a * b / ((a + b)**2 * (a + b + 1)))

    def prob_success_exceeds(self, threshold: float) -> float:
        """P(θ > threshold) — is the player's true rate above threshold?"""
        return 1 - stats.beta.cdf(threshold, self._alpha_post, self._beta_post)

    def predictive_prob_over(self, line: float, n_trials: int) -> float:
        """P(X_new > line | n_trials) using Beta-Binomial."""
        a, b = self._alpha_post, self._beta_post
        total = 0.0
        k = int(np.ceil(line + 0.001))
        for x in range(k, n_trials + 1):
            log_p = (
                gammaln(n_trials + 1) - gammaln(x + 1) - gammaln(n_trials - x + 1)
                + gammaln(a + b) - gammaln(a) - gammaln(b)
                + gammaln(a + x) + gammaln(b + n_trials - x)
                - gammaln(a + b + n_trials)
            )
            total += np.exp(log_p)
        return min(total, 1.0)

    def sample_rate(self, n: int = 10_000) -> np.ndarray:
        return stats.beta.rvs(self._alpha_post, self._beta_post, size=n)

    def sample_outcomes(self, n_trials: int, n: int = 10_000) -> np.ndarray:
        rates = self.sample_rate(n)
        return stats.binom.rvs(n_trials, rates)


# ──────────────────────────────────────────────────────────────────────────────
# Normal-Normal conjugate (for TOI, which is continuous and roughly normal)
# ──────────────────────────────────────────────────────────────────────────────

class NormalNormalModel:
    """
    Bayesian model for continuous outcomes (TOI, etc.).
    μ ~ Normal(mu0, tau0)    [prior on true mean]
    X | μ ~ Normal(μ, sigma) [known obs variance]
    Posterior: Normal-Normal conjugate update.
    """

    def __init__(self, mu0: float = 15.0, tau0: float = 5.0, sigma: float = 3.0):
        """
        mu0   : prior mean
        tau0  : prior std (uncertainty on mean)
        sigma : known observation noise std
        """
        self.mu0    = mu0
        self.tau0   = tau0
        self.sigma  = sigma
        self._mu_n  = mu0
        self._tau_n = tau0

    def set_prior(self, mean: float, std: float):
        self.mu0    = mean
        self.tau0   = std
        self._mu_n  = mean
        self._tau_n = std

    def update(self, observations: np.ndarray) -> "NormalNormalModel":
        obs = np.asarray(observations, dtype=float)
        obs = obs[~np.isnan(obs)]
        if len(obs) == 0:
            return self
        n    = len(obs)
        xbar = obs.mean()
        # Conjugate update
        var_prior = self.tau0**2
        var_obs   = self.sigma**2 / n
        self._mu_n  = (self.mu0 / var_prior + xbar / var_obs) / (1 / var_prior + 1 / var_obs)
        self._tau_n = np.sqrt(1 / (1 / var_prior + n / self.sigma**2))
        return self

    @property
    def posterior_mean(self) -> float:
        return self._mu_n

    @property
    def posterior_std(self) -> float:
        return self._tau_n

    def prob_over(self, line: float) -> float:
        """P(X_new > line) — predictive distribution includes obs noise."""
        pred_std = np.sqrt(self._tau_n**2 + self.sigma**2)
        return 1 - stats.norm.cdf(line, self._mu_n, pred_std)

    def sample(self, n: int = 10_000) -> np.ndarray:
        pred_std = np.sqrt(self._tau_n**2 + self.sigma**2)
        return stats.norm.rvs(self._mu_n, pred_std, size=n)

    def credible_interval(self, ci: float = 0.90) -> tuple:
        pred_std = np.sqrt(self._tau_n**2 + self.sigma**2)
        lo = (1 - ci) / 2
        hi = 1 - lo
        return (
            stats.norm.ppf(lo, self._mu_n, pred_std),
            stats.norm.ppf(hi, self._mu_n, pred_std),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Bayesian updater — wraps the right model for each prop type
# ──────────────────────────────────────────────────────────────────────────────

PROP_MODEL_MAP = {
    "shots":   PoissonGammaModel,
    "goals":   PoissonGammaModel,
    "assists": PoissonGammaModel,
    "points":  PoissonGammaModel,
    "hits":    PoissonGammaModel,
    "blocks":  PoissonGammaModel,
    "toi":     NormalNormalModel,
}

PROP_PRIORS = {
    "shots":   {"alpha_prior": 3.0,  "beta_prior": 1.0},    # ~3 shots/game
    "goals":   {"alpha_prior": 0.35, "beta_prior": 1.0},
    "assists": {"alpha_prior": 0.5,  "beta_prior": 1.0},
    "points":  {"alpha_prior": 0.85, "beta_prior": 1.0},
    "hits":    {"alpha_prior": 2.0,  "beta_prior": 1.0},
    "blocks":  {"alpha_prior": 1.2,  "beta_prior": 1.0},
    "toi":     {"mu0": 15.0, "tau0": 4.0, "sigma": 3.5},
}


def build_bayesian_model(
    prop_type: str,
    observations: np.ndarray,
    season_mean: Optional[float] = None,
) -> object:
    """
    Factory: build and fit a Bayesian model for the given prop type.

    Parameters
    ----------
    prop_type    : 'shots','goals','assists','points','hits','blocks','toi'
    observations : array of per-game observed values (most recent N games)
    season_mean  : season-average from NST — used to set informative prior

    Returns a fitted model with .prob_over(), .posterior_mean, .sample() etc.
    """
    model_cls = PROP_MODEL_MAP.get(prop_type, PoissonGammaModel)
    priors    = PROP_PRIORS.get(prop_type, {})
    model     = model_cls(**priors)

    if season_mean is not None and hasattr(model, "set_prior_from_season"):
        model.set_prior_from_season(season_mean, season_n=15.0)
    elif season_mean is not None and hasattr(model, "set_prior"):
        model.set_prior(season_mean, priors.get("tau0", 4.0))

    model.update(observations)
    return model
