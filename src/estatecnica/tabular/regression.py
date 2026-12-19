"""Separate fitted OLS inference from held-out regression metrics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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


def fit_ols_summary(X: pd.DataFrame, y: pd.Series,
                    add_intercept=True) -> OlsSummaryResult:
    """Fit numeric OLS and return training-fit statistics, not test scores."""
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
    fitted = sm.OLS(y, design).fit()
    intervals = fitted.conf_int()
    coefficients = pd.DataFrame({
        "estimate": fitted.params,
        "std_error": fitted.bse,
        "p_value": fitted.pvalues,
        "ci_lower": intervals.iloc[:, 0],
        "ci_upper": intervals.iloc[:, 1],
    })
    return OlsSummaryResult(
        coefficients, float(fitted.rsquared), float(fitted.rsquared_adj),
        float(fitted.aic), float(fitted.bic), len(y),
        pd.Series(fitted.fittedvalues, index=y.index, name="fitted"),
        pd.Series(fitted.resid, index=y.index, name="residual"),
    )


def regression_metrics(y_true, y_pred, mape_zero="nan") -> dict:
    """Return held-out prediction errors; explicitly handle zero actuals.

    ``mape_zero='nan'`` returns NaN MAPE if any actual is zero. ``'omit'``
    calculates it on nonzero rows, reporting the omitted count. ``'raise'``
    rejects zero actuals. Adjusted R² and AIC/BIC belong to fitted-model
    summaries and are intentionally absent.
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
    return {"rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted)),
            "r2": float(r2_score(actual, predicted)),
            "mape": mape, "mape_omitted_zero_count": int(zero.sum()) if mape_zero == "omit" else 0}
