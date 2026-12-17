"""Numeric outlier diagnostics and train-fitted handling for tabular data."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation, t
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _frame(X):
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
    else:
        values = np.asarray(X)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional numeric table")
        frame = pd.DataFrame(values)
    if frame.empty or frame.shape[1] == 0 or not frame.columns.is_unique:
        raise ValueError("X must have rows and unique feature columns")
    try:
        values = frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain numeric values") from exc
    if not np.isfinite(values).all():
        raise ValueError("X must contain finite values; handle missing data separately")
    return frame, values


def _series(values):
    if isinstance(values, pd.Series):
        series = values.copy()
    else:
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError("values must be one-dimensional")
        series = pd.Series(array)
    if len(series) < 3:
        raise ValueError("at least three observations are required")
    try:
        numeric = series.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("values must be numeric") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("values must be finite; handle missing data separately")
    return series, numeric


def _bounds(X, method, threshold):
    frame, values = _frame(X)
    if method not in ("iqr", "mad"):
        raise ValueError("method must be 'iqr' or 'mad'")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")
    if method == "iqr":
        center = np.percentile(values, 25, axis=0)
        scale = np.percentile(values, 75, axis=0) - center
        upper_center = center + scale
    else:
        center = np.median(values, axis=0)
        scale = median_abs_deviation(values, axis=0, scale="normal")
        upper_center = center
    lower = center - threshold * scale
    upper = upper_center + threshold * scale
    zero = scale == 0
    lower[zero], upper[zero] = -np.inf, np.inf
    return frame, values, lower, upper, zero


def outlier_flags(X, method="iqr", threshold=None) -> pd.DataFrame:
    """Flag values outside per-feature IQR or normal-scaled MAD bounds."""
    threshold = (1.5 if method == "iqr" else 3.5) if threshold is None else threshold
    frame, values, lower, upper, _ = _bounds(X, method, threshold)
    return pd.DataFrame((values < lower) | (values > upper), index=frame.index, columns=frame.columns)


def outlier_report(X, method="iqr", threshold=None) -> pd.DataFrame:
    """Return fitted bounds and flag counts for each numeric feature."""
    threshold = (1.5 if method == "iqr" else 3.5) if threshold is None else threshold
    frame, values, lower, upper, zero = _bounds(X, method, threshold)
    flagged = (values < lower) | (values > upper)
    return pd.DataFrame({
        "lower": lower, "upper": upper, "count": flagged.sum(axis=0),
        "fraction": flagged.mean(axis=0),
        "status": np.where(zero, "zero_spread", "ok"),
    }, index=frame.columns)


def add_outlier_flags(X: pd.DataFrame, method="iqr", threshold=None) -> pd.DataFrame:
    """Append per-feature Boolean flags without modifying original values."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    flags = outlier_flags(X, method=method, threshold=threshold)
    names = [f"{name}_outlier" for name in flags.columns]
    if len(set(names)) != len(names) or set(names) & set(X.columns):
        raise ValueError("outlier flag column names must be unique")
    result = X.copy()
    for name, column in zip(names, flags.columns):
        result[name] = flags[column]
    return result


class OutlierClipper(TransformerMixin, BaseEstimator):
    """Clip features using IQR or MAD bounds learned during ``fit``."""

    def __init__(self, method="iqr", threshold=None):
        self.method = method
        self.threshold = threshold

    def fit(self, X, y=None):
        threshold = (1.5 if self.method == "iqr" else 3.5) if self.threshold is None else self.threshold
        frame, values, lower, upper, _ = _bounds(X, self.method, threshold)
        self.lower_bounds_ = lower
        self.upper_bounds_ = upper
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_bounds_")
        frame, values = _frame(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")
        if isinstance(X, pd.DataFrame) and not np.array_equal(frame.columns, self.feature_names_in_):
            raise ValueError("X columns must match fit columns in the same order")
        clipped = np.clip(values, self.lower_bounds_, self.upper_bounds_)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(clipped, index=X.index, columns=X.columns)
        return clipped

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "lower_bounds_")
        return self.feature_names_in_.copy()


@dataclass(frozen=True)
class GrubbsResult:
    """Two-sided Grubbs decision for the most extreme observation."""

    is_outlier: bool
    position: int
    index: Any
    value: float
    statistic: float
    critical_value: float
    alpha: float


def grubbs_test(values, alpha=0.05) -> GrubbsResult:
    """Test one extreme value under an approximately normal, independent sample."""
    series, sample = _series(values)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    n = len(sample)
    spread = sample.std(ddof=1)
    if spread == 0:
        raise ValueError("Grubbs' test requires nonconstant data")
    position = int(np.argmax(np.abs(sample - sample.mean())))
    statistic = float(abs(sample[position] - sample.mean()) / spread)
    quantile = t.ppf(1 - alpha / (2 * n), n - 2)
    critical = float((n - 1) / np.sqrt(n) * np.sqrt(quantile**2 / (n - 2 + quantile**2)))
    return GrubbsResult(statistic > critical, position, series.index[position],
                        float(sample[position]), statistic, critical, float(alpha))


@dataclass(frozen=True)
class ESDResult:
    """Generalized ESD decisions and step statistics in original row order."""

    mask: pd.Series
    steps: pd.DataFrame
    n_outliers: int
    alpha: float
    max_outliers: int


def generalized_esd_test(values, max_outliers, alpha=0.05) -> ESDResult:
    """Run Rosner's two-sided generalized ESD test on near-normal data.

    NIST reports the critical-value approximation as reasonably accurate for
    at least 15 observations and very accurate for at least 25.
    """
    series, sample = _series(values)
    n = len(sample)
    if n < 15:
        raise ValueError("generalized ESD requires at least 15 observations")
    if not isinstance(max_outliers, int) or isinstance(max_outliers, bool) or not 1 <= max_outliers <= n - 3:
        raise ValueError("max_outliers must be between 1 and n - 3")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    remaining = np.arange(n)
    steps = []
    for step in range(1, max_outliers + 1):
        current = sample[remaining]
        spread = current.std(ddof=1)
        if spread == 0:
            raise ValueError("generalized ESD requires nonconstant data at each step")
        local = int(np.argmax(np.abs(current - current.mean())))
        position = int(remaining[local])
        statistic = float(abs(sample[position] - current.mean()) / spread)
        size = len(current)
        quantile = t.ppf(1 - alpha / (2 * size), size - 2)
        critical = float((size - 1) / np.sqrt(size) * np.sqrt(quantile**2 / (size - 2 + quantile**2)))
        steps.append({"step": step, "position": position, "index": series.index[position],
                      "value": float(sample[position]), "statistic": statistic,
                      "critical_value": critical, "exceeds": statistic > critical})
        remaining = np.delete(remaining, local)
    table = pd.DataFrame(steps)
    supported = table.loc[table["exceeds"], "step"]
    count = int(supported.max()) if len(supported) else 0
    mask = pd.Series(False, index=series.index, name="outlier")
    mask.iloc[table["position"].iloc[:count].to_numpy()] = True
    return ESDResult(mask, table, count, float(alpha), max_outliers)
