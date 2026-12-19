"""Goodness-of-fit tests that account for fitted distribution parameters."""

from dataclasses import dataclass
from inspect import signature

import numpy as np
from scipy import stats


_CONTINUOUS = {
    "normal": stats.norm,
    "exponential": stats.expon,
    "gamma": stats.gamma,
    "lognormal": stats.lognorm,
    "weibull": stats.weibull_min,
}


@dataclass(frozen=True)
class DistributionGoFResult:
    """A fitted-family test with Monte Carlo calibrated p-value."""

    distribution: str
    statistic_name: str
    statistic: float
    p_value: float
    fitted_parameters: dict
    n_observations: int
    n_mc_samples: int


def fitted_distribution_gof(data, distribution="normal", statistic="ad",
                            n_mc_samples=999, random_state=42,
                            known_params=None) -> DistributionGoFResult:
    """Refit unknown parameters in each simulated goodness-of-fit sample.

    ``known_params`` is for parameters genuinely specified before seeing data,
    such as a physically fixed zero location. This tests a continuous family;
    observations should be independent and identically distributed.
    """
    if distribution not in _CONTINUOUS:
        raise ValueError(f"distribution must be one of {tuple(_CONTINUOUS)}")
    if statistic not in ("ad", "ks", "cvm"):
        raise ValueError("statistic must be 'ad', 'ks', or 'cvm'")
    if not isinstance(n_mc_samples, int) or isinstance(n_mc_samples, bool) or n_mc_samples < 99:
        raise ValueError("n_mc_samples must be an integer of at least 99")
    values = np.asarray(data, dtype=float)
    if values.ndim != 1 or len(values) < 8 or not np.isfinite(values).all():
        raise ValueError("data must contain at least eight finite numeric values")
    if known_params is not None and not isinstance(known_params, dict):
        raise ValueError("known_params must be a dictionary")
    random_keyword = ("rng" if "rng" in signature(stats.goodness_of_fit).parameters
                      else "random_state")
    result = stats.goodness_of_fit(
        _CONTINUOUS[distribution], values, statistic=statistic,
        n_mc_samples=n_mc_samples, known_params=known_params,
        **{random_keyword: np.random.default_rng(random_state)},
    )
    params = result.fit_result.params
    return DistributionGoFResult(
        distribution, statistic, float(result.statistic), float(result.pvalue),
        params._asdict() if hasattr(params, "_asdict") else dict(params),
        len(values), n_mc_samples,
    )
