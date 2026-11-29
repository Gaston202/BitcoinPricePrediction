"""Probabilistic and Deflated Sharpe Ratios (Bailey & López de Prado 2012, 2014).

The agent's settings were the best of many tries on the development period: 48 interval presets and 4
analyst teams per candle size. The best of N noisy Sharpe ratios is biased upwards even when no strategy
has any skill. The Deflated Sharpe Ratio (DSR) answers: how likely is the true Sharpe above zero, once the
selection among N trials and the non-normal returns are accounted for?

* `probabilistic_sharpe`  P(true Sharpe > benchmark) for one return series, corrected for skew and
                          fat tails (BTC returns have excess kurtosis 16-37, docs/02).
* `expected_max_sharpe`   the Sharpe the best of N skill-less trials reaches by luck alone.
* `deflated_sharpe`       the probabilistic Sharpe against that luck threshold.

All Sharpe ratios here are per candle (not annualized), as the formulas require.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe_per_bar(returns: np.ndarray) -> float:
    sd = returns.std(ddof=1)
    return float(returns.mean() / sd) if sd > 0 else 0.0


def probabilistic_sharpe(returns: np.ndarray, benchmark: float = 0.0) -> float:
    """P(true per-candle Sharpe > benchmark) given the observed returns (Bailey & López de Prado 2012)."""
    returns = np.asarray(returns, dtype=float)
    n = len(returns)
    if n < 3:
        return float("nan")
    sr = sharpe_per_bar(returns)
    skew = stats.skew(returns)
    kurt = stats.kurtosis(returns, fisher=False)  # 3 for a normal distribution
    variance = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if variance <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - benchmark) * np.sqrt(n - 1) / np.sqrt(variance)))


def expected_max_sharpe(trial_sharpes: np.ndarray, n_trials: int | None = None) -> float:
    """Expected maximum per-candle Sharpe of `n_trials` trials with no skill (default: len(trial_sharpes)).

    The spread of the observed trial Sharpes sets the noise level (Bailey & López de Prado 2014, eq. 8).
    Passing a larger `n_trials` counts trials whose Sharpe is not comparable to these (another candle size)
    without mixing their scale into the spread.
    """
    trials = np.asarray(trial_sharpes, dtype=float)
    n = len(trials) if n_trials is None else n_trials
    if n < 2 or len(trials) < 2:
        return 0.0
    spread = trials.std(ddof=1)
    return float(
        spread * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e)))
    )


def deflated_sharpe(returns: np.ndarray, trial_sharpes: np.ndarray, n_trials: int | None = None) -> dict:
    """DSR of the selected strategy's returns, given the per-candle Sharpe of the trials it was chosen from."""
    n = len(trial_sharpes) if n_trials is None else n_trials
    threshold = expected_max_sharpe(trial_sharpes, n)
    return {
        "sharpe_per_bar": sharpe_per_bar(np.asarray(returns, dtype=float)),
        "n_trials": n,
        "luck_threshold_per_bar": threshold,
        "psr": probabilistic_sharpe(returns),
        "dsr": probabilistic_sharpe(returns, threshold),
    }
