"""Statistical tests and simulations for numeric tabular data."""

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


def simulate_one_sample_ttest(
    sample_size: int = 30,
    population_mean: float = 0,
    sample_mean: float = 2,
    std_dev: float = 3,
    n_simulations: int = 1000,
    alpha: float = 0.05,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Simulate one-sample t-tests on normal samples and return each result.

    Each simulated sample has ``sample_size`` observations drawn with the given
    mean and standard deviation. ``population_mean`` is the null hypothesis.
    The returned columns are ``T-Statistic``, ``P-Value``, and ``Reject Null``.
    Supply ``seed`` for reproducible, independent runs.
    """
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 2:
        raise ValueError("sample_size must be an integer of at least 2")
    if not isinstance(n_simulations, int) or isinstance(n_simulations, bool) or n_simulations < 1:
        raise ValueError("n_simulations must be a positive integer")
    if not np.isfinite(std_dev) or std_dev <= 0:
        raise ValueError("std_dev must be a finite positive number")
    if not np.isfinite(population_mean) or not np.isfinite(sample_mean):
        raise ValueError("population_mean and sample_mean must be finite")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    rng = np.random.default_rng(seed)
    samples = rng.normal(sample_mean, std_dev, size=(n_simulations, sample_size))
    t_statistics, p_values = stats.ttest_1samp(samples, population_mean, axis=1)
    return pd.DataFrame(
        {
            "T-Statistic": t_statistics,
            "P-Value": p_values,
            "Reject Null": p_values < alpha,
        }
    )
