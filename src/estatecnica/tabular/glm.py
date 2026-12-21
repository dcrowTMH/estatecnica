"""Inferential summaries for binary logit and log-linked GLMs."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import (PerfectSeparationError,
                                            PerfectSeparationWarning)

from .regression import _ols_inputs


@dataclass(frozen=True)
class GlmSummaryResult:
    """Coefficient inference and training-fit diagnostics for one GLM."""

    family: str
    link: str
    coefficients: pd.DataFrame
    deviance: float
    pearson_chi2: float
    dispersion_ratio: float
    overdispersed: bool
    pseudo_r_squared: float
    aic: float
    n_observations: int
    df_resid: float
    fitted: pd.Series
    residuals: pd.Series
    cov_type: str


def _check_options(cov_type, alpha):
    if cov_type not in ("nonrobust", "HC0", "HC1", "HC3"):
        raise ValueError("cov_type must be nonrobust, HC0, HC1, or HC3")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def _check_vector(values, index, name, positive=False):
    if values is None:
        return None
    if isinstance(values, pd.Series) and not values.index.equals(index):
        raise ValueError(f"{name} index must match X and y")
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim != 1 or len(array) != len(index) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have one finite value per row")
    if positive and (array <= 0).any():
        raise ValueError(f"{name} must be strictly positive")
    return pd.Series(array, index=index, name=name)


def _check_count_target(y):
    values = y.to_numpy(dtype=float)
    if (values < 0).any() or (np.abs(values - np.round(values)) > 1e-8).any():
        raise ValueError("count y must contain nonnegative integer counts")


def _summarize(fitted, y, family, link, alpha, cov_type):
    intervals = fitted.conf_int(alpha=alpha)
    coefficients = pd.DataFrame({
        "estimate": fitted.params,
        "exp_estimate": np.exp(fitted.params),
        "std_error": fitted.bse,
        "z_stat": fitted.tvalues,
        "p_value": fitted.pvalues,
        "ci_lower": intervals.iloc[:, 0],
        "ci_upper": intervals.iloc[:, 1],
        "exp_ci_lower": np.exp(intervals.iloc[:, 0]),
        "exp_ci_upper": np.exp(intervals.iloc[:, 1]),
    })
    dispersion = float(fitted.pearson_chi2 / fitted.df_resid)
    pseudo = float(1 - fitted.llf / fitted.llnull) if family == "binomial" else float("nan")
    predicted = pd.Series(fitted.fittedvalues, index=y.index, name="fitted")
    return GlmSummaryResult(
        family=family, link=link, coefficients=coefficients,
        deviance=float(fitted.deviance), pearson_chi2=float(fitted.pearson_chi2),
        dispersion_ratio=dispersion,
        overdispersed=bool(family == "poisson" and dispersion > 1.5),
        pseudo_r_squared=pseudo, aic=float(fitted.aic),
        n_observations=len(y), df_resid=float(fitted.df_resid),
        fitted=predicted,
        residuals=pd.Series(y - predicted, index=y.index, name="residual"),
        cov_type=cov_type,
    )


def fit_logit_summary(X: pd.DataFrame, y: pd.Series,
                      add_intercept=True, cov_type="nonrobust",
                      alpha=0.05) -> GlmSummaryResult:
    """Fit binary 0/1 logistic inference and report odds ratios."""
    design = _ols_inputs(X, y, add_intercept)
    _check_options(cov_type, alpha)
    values = y.to_numpy(dtype=float)
    if not np.isin(values, [0, 1]).all() or len(np.unique(values)) != 2:
        raise ValueError("binary logit requires both 0 and 1 outcomes")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerfectSeparationWarning)
            fitted = sm.GLM(y, design, family=sm.families.Binomial()).fit(cov_type=cov_type)
    except (PerfectSeparationError, PerfectSeparationWarning, np.linalg.LinAlgError) as exc:
        raise ValueError("binary logit could not be fitted; check separation and rank") from exc
    if not fitted.converged:
        raise ValueError("binary logit did not converge")
    return _summarize(fitted, y, "binomial", "logit", alpha, cov_type)


def fit_glm_summary(X: pd.DataFrame, y: pd.Series, family="poisson",
                    exposure=None, offset=None, add_intercept=True,
                    cov_type="HC3", alpha=0.05) -> GlmSummaryResult:
    """Fit Poisson counts or positive Gamma outcomes with a log link.

    Exposure is a strictly positive multiplicative opportunity measure and
    enters the linear predictor as its logarithm. Offset is already on the
    log scale. Supply aligned training rows only.
    """
    design = _ols_inputs(X, y, add_intercept)
    _check_options(cov_type, alpha)
    if family not in ("poisson", "gamma"):
        raise ValueError("family must be poisson or gamma")
    values = y.to_numpy(dtype=float)
    if family == "poisson":
        _check_count_target(y)
        distribution = sm.families.Poisson()
    else:
        if (values <= 0).any():
            raise ValueError("Gamma y must contain strictly positive values")
        if exposure is not None:
            raise ValueError("exposure is supported only for Poisson counts")
        distribution = sm.families.Gamma(link=sm.families.links.Log())
    checked_exposure = _check_vector(exposure, y.index, "exposure", positive=True)
    checked_offset = _check_vector(offset, y.index, "offset")
    fitted = sm.GLM(
        y, design, family=distribution,
        exposure=checked_exposure.to_numpy() if checked_exposure is not None else None,
        offset=checked_offset.to_numpy() if checked_offset is not None else None,
    ).fit(cov_type=cov_type)
    if not fitted.converged:
        raise ValueError(f"{family} GLM did not converge")
    return _summarize(fitted, y, family, "log", alpha, cov_type)
