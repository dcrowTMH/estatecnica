"""Simulation calibration for a finite CUSUM monitoring horizon."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import median_abs_deviation

from .online import _valid_series


@dataclass(frozen=True)
class CusumCalibration:
    """A decision limit and its simulated in-control signal probability."""

    h: float
    k: float
    horizon: int
    target_false_signal_probability: float
    estimated_false_signal_probability: float
    n_simulations: int
    scale_method: str


def calibrate_cusum_limit(
    baseline, k=0.5, horizon=100, false_signal_probability=0.05,
    n_simulations=2000, random_state=42, scale_method="std",
) -> CusumCalibration:
    """Choose ``h`` by simulating independent Gaussian in-control runs.

    Each run re-estimates its mean and scale from a baseline of the same length
    as the supplied one. The target is the probability of at least one alarm
    event during ``horizon`` observations, not a universal false-alarm rate.
    """
    values = _valid_series(baseline, "baseline", 30)
    if not np.isfinite(k) or k < 0:
        raise ValueError("k must be finite and nonnegative")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(n_simulations, int) or isinstance(n_simulations, bool) or n_simulations < 100:
        raise ValueError("n_simulations must be an integer of at least 100")
    if not np.isfinite(false_signal_probability) or not 0 < false_signal_probability < 1:
        raise ValueError("false_signal_probability must be between 0 and 1")
    if scale_method not in ("std", "mad", "moving_range"):
        raise ValueError("scale_method must be 'std', 'mad', or 'moving_range'")
    observed_sigma = values.std(ddof=1)
    if observed_sigma <= 0:
        raise ValueError("baseline scale must be positive")
    simulated = np.random.default_rng(random_state).normal(
        values.mean(), observed_sigma, (n_simulations, len(values) + horizon)
    )
    simulated_baselines = simulated[:, :len(values)]
    means = simulated_baselines.mean(axis=1)
    if scale_method == "std":
        scales = simulated_baselines.std(axis=1, ddof=1)
    elif scale_method == "mad":
        scales = median_abs_deviation(simulated_baselines, axis=1, scale="normal")
    else:
        scales = np.abs(np.diff(simulated_baselines, axis=1)).mean(axis=1) / 1.128
    standardized = (simulated[:, len(values):] - means[:, None]) / scales[:, None]
    positive = np.zeros(n_simulations)
    negative = np.zeros(n_simulations)
    maxima = np.zeros(n_simulations)
    for position in range(horizon):
        positive = np.maximum(0, positive + standardized[:, position] - k)
        negative = np.maximum(0, negative - standardized[:, position] - k)
        maxima = np.maximum(maxima, np.maximum(positive, negative))
    limit = float(np.quantile(maxima, 1 - false_signal_probability, method="higher"))
    return CusumCalibration(
        limit, float(k), horizon, float(false_signal_probability),
        float(np.mean(maxima > limit)), n_simulations, scale_method,
    )
