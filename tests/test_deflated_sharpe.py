"""Probabilistic and Deflated Sharpe Ratios: known values and the selection-bias correction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import deflated_sharpe as ds
from src.evaluation.agent_experiments import TUNING_TEAM, trial_sharpes
from src.evaluation.baselines import periods_per_year


def test_psr_is_one_half_for_a_zero_mean_and_near_one_for_a_clear_edge():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 5_000)
    assert ds.probabilistic_sharpe(noise - noise.mean()) == pytest.approx(0.5, abs=1e-9)
    assert ds.probabilistic_sharpe(rng.normal(0.002, 0.01, 5_000)) > 0.999


def test_fat_tails_lower_the_psr_of_the_same_sharpe():
    rng = np.random.default_rng(1)

    def symmetric(x: np.ndarray, sharpe: float = 0.3) -> np.ndarray:
        """Mirror the sample (zero skew), scale to unit std and shift to the given per-candle Sharpe."""
        x = np.concatenate([x, -x])
        return x / x.std(ddof=1) + sharpe

    normal, fat = symmetric(rng.normal(0, 1, 100)), symmetric(rng.standard_t(3, 100))
    assert ds.sharpe_per_bar(normal) == pytest.approx(ds.sharpe_per_bar(fat))
    assert ds.probabilistic_sharpe(fat) < ds.probabilistic_sharpe(normal)


def test_luck_threshold_matches_the_best_of_n_skill_less_trials():
    rng = np.random.default_rng(2)
    n_trials, n_bars, n_experiments = 50, 500, 40

    def skill_less_trials() -> np.ndarray:
        return np.array([ds.sharpe_per_bar(rng.normal(0, 1, n_bars)) for _ in range(n_trials)])

    experiments = [skill_less_trials() for _ in range(n_experiments)]
    observed_best = np.mean([trials.max() for trials in experiments])
    predicted_best = np.mean([ds.expected_max_sharpe(trials) for trials in experiments])
    assert predicted_best == pytest.approx(observed_best, rel=0.15)
    assert ds.expected_max_sharpe(np.array([0.1])) == 0.0  # one trial: nothing was selected


def test_dsr_is_below_psr_when_many_configurations_were_tried():
    rng = np.random.default_rng(3)
    returns = rng.normal(0.001, 0.01, 2_000)
    trials = rng.normal(0.0, 0.03, 52)
    result = ds.deflated_sharpe(returns, trials)
    assert result["n_trials"] == 52
    assert result["luck_threshold_per_bar"] > 0
    assert result["dsr"] < result["psr"]


def test_trial_sharpes_are_converted_to_per_candle_and_counted_once():
    grid = pd.DataFrame({"interval": ["4h"] * 3 + ["1D"] * 2, "sharpe": [1.0, 2.0, 3.0, 0.5, 1.5]})
    # The tuning team's row repeats a grid point (same team, chosen preset): it must not count twice.
    teams = pd.DataFrame(
        {"interval": ["4h", "4h", "1D", "1D"], "team": [TUNING_TEAM, "other", TUNING_TEAM, "other"]}
    ).assign(sharpe=[3.0, 4.0, 1.5, 2.5])
    four_hour = trial_sharpes(grid, teams, ("4h",))
    assert four_hour == pytest.approx(np.array([1.0, 2.0, 3.0, 4.0]) / np.sqrt(periods_per_year("4h")))
    assert len(trial_sharpes(grid, teams, ("4h", "1D"))) == 7


def test_counting_more_trials_raises_the_threshold_without_changing_the_spread():
    trials = np.random.default_rng(4).normal(0, 0.02, 52)
    assert ds.expected_max_sharpe(trials, 156) > ds.expected_max_sharpe(trials) > 0
    returns = np.random.default_rng(5).normal(0.001, 0.01, 2_000)
    assert ds.deflated_sharpe(returns, trials, 156)["dsr"] < ds.deflated_sharpe(returns, trials)["dsr"]
    assert ds.deflated_sharpe(returns, trials, 156)["n_trials"] == 156
