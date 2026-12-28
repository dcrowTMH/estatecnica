"""Separate fitted OLS inference from held-out regression metrics."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera


@dataclass(frozen=True)
class OlsSummaryResult:
    """Statistics describing one fitted OLS model and its training rows."""

    coefficients: pd.DataFrame
    r_squared: float
    adjusted_r_squared: float
    aic: float
    bic: float
    n_observations: int
    fitted: pd.Series
    residuals: pd.Series
    f_statistic: float = float("nan")
    f_pvalue: float = float("nan")
    residual_std_error: float = float("nan")
    cov_type: str = "nonrobust"
    df_resid: float = float("nan")
    covariance: Optional[pd.DataFrame] = None


def make_linear_regression(fit_intercept=True, scale=True) -> Pipeline:
    """Build a numeric linear predictor with scaling fitted inside each fold."""
    if not isinstance(fit_intercept, bool) or not isinstance(scale, bool):
        raise ValueError("fit_intercept and scale must be Boolean")
    return Pipeline([("scale", StandardScaler() if scale else "passthrough"),
                     ("model", LinearRegression(fit_intercept=fit_intercept))])


def _ols_inputs(X, y, add_intercept):
    if (not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or
            X.empty or not X.columns.is_unique or not X.index.equals(y.index)):
        raise ValueError("X and y need aligned pandas rows and unique feature columns")
    if not isinstance(add_intercept, bool):
        raise ValueError("add_intercept must be Boolean")
    try:
        predictors = X.to_numpy(dtype=float)
        target = y.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X and y must be numeric") from exc
    if not np.isfinite(predictors).all() or not np.isfinite(target).all():
        raise ValueError("X and y must be finite")
    if len(y) <= X.shape[1] + int(add_intercept):
        raise ValueError("need more rows than fitted parameters")
    design = sm.add_constant(X, has_constant="add") if add_intercept else X
    if np.linalg.matrix_rank(design.to_numpy(dtype=float)) < design.shape[1]:
        raise ValueError("design matrix is rank deficient; remove redundant columns")
    return design


def fit_ols_summary(X: pd.DataFrame, y: pd.Series, add_intercept=True,
                    cov_type="nonrobust", cov_kwds=None, alpha=0.05,
                    compute_vif=True) -> OlsSummaryResult:
    """Fit numeric OLS and return training-fit statistics, not test scores."""
    design = _ols_inputs(X, y, add_intercept)
    if cov_type not in ("nonrobust", "HC0", "HC1", "HC3", "HAC"):
        raise ValueError("cov_type must be nonrobust, HC0, HC1, HC3, or HAC")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not isinstance(compute_vif, bool):
        raise ValueError("compute_vif must be Boolean")
    if cov_type == "HAC" and (not isinstance(cov_kwds, dict) or
                              not isinstance(cov_kwds.get("maxlags"), int) or
                              cov_kwds["maxlags"] < 0):
        raise ValueError("HAC requires cov_kwds={'maxlags': nonnegative integer} and ordered rows")
    fitted = sm.OLS(y, design).fit(cov_type=cov_type, cov_kwds=cov_kwds)
    intervals = fitted.conf_int(alpha=alpha)
    coefficients = pd.DataFrame({
        "estimate": fitted.params,
        "std_error": fitted.bse,
        "t_stat": fitted.tvalues,
        "p_value": fitted.pvalues,
        "ci_lower": intervals.iloc[:, 0],
        "ci_upper": intervals.iloc[:, 1],
    })
    coefficients["vif"] = np.nan
    if compute_vif:
        matrix = design.to_numpy(dtype=float)
        for position, term in enumerate(design.columns):
            if add_intercept and position == 0:
                continue
            coefficients.loc[term, "vif"] = float(variance_inflation_factor(matrix, position))
    return OlsSummaryResult(
        coefficients, float(fitted.rsquared), float(fitted.rsquared_adj),
        float(fitted.aic), float(fitted.bic), len(y),
        pd.Series(fitted.fittedvalues, index=y.index, name="fitted"),
        pd.Series(fitted.resid, index=y.index, name="residual"),
        float(fitted.fvalue) if fitted.fvalue is not None else float("nan"),
        float(fitted.f_pvalue) if fitted.f_pvalue is not None else float("nan"),
        float(np.sqrt(fitted.mse_resid)), cov_type, float(fitted.df_resid),
        fitted.cov_params().loc[coefficients.index, coefficients.index].copy(),
    )


def ols_influence_diagnostics(X: pd.DataFrame, y: pd.Series,
                              add_intercept=True) -> pd.DataFrame:
    """Return row influence measures; flags use simple screening thresholds."""
    design = _ols_inputs(X, y, add_intercept)
    influence = sm.OLS(y, design).fit().get_influence()
    n, p = design.shape
    leverage = influence.hat_matrix_diag
    cooks = influence.cooks_distance[0]
    return pd.DataFrame({
        "leverage": leverage,
        "studentized_residual": influence.resid_studentized_external,
        "cooks_distance": cooks,
        "dffits": influence.dffits[0],
        "high_leverage_flag": leverage > 2 * p / n,
        "influential_flag": cooks > 4 / n,
    }, index=y.index)


def ols_assumption_tests(X: pd.DataFrame, y: pd.Series,
                         add_intercept=True) -> dict:
    """Return descriptive OLS diagnostics; tests do not establish causality."""
    design = _ols_inputs(X, y, add_intercept)
    fitted = sm.OLS(y, design).fit()
    bp_lm, bp_p, _, _ = het_breuschpagan(fitted.resid, design)
    jb, jb_p, _, _ = jarque_bera(fitted.resid)
    return {"breusch_pagan_statistic": float(bp_lm),
            "breusch_pagan_p_value": float(bp_p),
            "jarque_bera_statistic": float(jb),
            "jarque_bera_p_value": float(jb_p),
            "durbin_watson": float(durbin_watson(fitted.resid)),
            "condition_number": float(fitted.condition_number)}


def regression_metrics(y_true, y_pred, mape_zero="nan",
                       n_features: Optional[int] = None) -> dict:
    """Return held-out prediction errors; explicitly handle zero actuals.

    ``mape_zero='nan'`` returns NaN MAPE if any actual is zero. ``'omit'``
    calculates it on nonzero rows, reporting the omitted count. ``'raise'``
    rejects zero actuals. Adjusted R² is included only when ``n_features``
    is supplied; AIC/BIC belong to fitted-model summaries.
    """
    actual, predicted = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if (actual.ndim != 1 or predicted.shape != actual.shape or len(actual) < 2 or
            not np.isfinite(actual).all() or not np.isfinite(predicted).all()):
        raise ValueError("actual and predicted must be matching finite vectors with at least two rows")
    if mape_zero not in ("nan", "omit", "raise"):
        raise ValueError("mape_zero must be 'nan', 'omit', or 'raise'")
    zero = actual == 0
    if zero.any() and mape_zero == "raise":
        raise ValueError("MAPE is undefined when actual values are zero")
    if zero.any() and mape_zero == "nan":
        mape = float("nan")
    elif (~zero).any():
        mape = float(np.mean(np.abs((actual[~zero] - predicted[~zero]) / actual[~zero])))
    else:
        mape = float("nan")
    if n_features is not None and (not isinstance(n_features, int) or
                                   isinstance(n_features, bool) or n_features < 0 or
                                   len(actual) <= n_features + 1):
        raise ValueError("n_features requires at least n_features + 2 observations")
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.divide(2 * np.abs(actual - predicted), denominator,
                      out=np.zeros_like(actual), where=denominator != 0)
    r2 = float(r2_score(actual, predicted))
    results = {"rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted)),
            "r2": r2,
            "mape": mape, "mape_omitted_zero_count": int(zero.sum()) if mape_zero == "omit" else 0,
            "smape": float(np.mean(smape)),
            "max_error": float(np.max(np.abs(actual - predicted)))}
    if n_features is not None:
        results["adjusted_r_squared"] = float(
            1 - (1 - r2) * (len(actual) - 1) / (len(actual) - n_features - 1))
    return results
