"""Prediction intervals calibrated on observations withheld from model fitting."""

import math

import numpy as np
import pandas as pd


def conformal_regression_intervals(fitted_model, X_cal, y_cal, X_test,
                                   alpha=0.1) -> pd.DataFrame:
    """Return split-conformal intervals with marginal coverage under exchangeability.

    ``fitted_model`` must have been fitted without using calibration or test
    rows. Calibration and future test observations must be exchangeable for
    the finite-sample coverage statement to apply. The interval uses absolute
    residuals and the ceil((n + 1) * (1 - alpha)) order statistic.
    """
    if not hasattr(fitted_model, "predict"):
        raise TypeError("fitted_model must provide predict")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if len(X_cal) != len(y_cal) or len(X_cal) == 0 or len(X_test) == 0:
        raise ValueError("calibration inputs must align and both sets must be nonempty")
    if isinstance(X_cal, (pd.DataFrame, pd.Series)) and isinstance(y_cal, pd.Series):
        if not X_cal.index.equals(y_cal.index):
            raise ValueError("X_cal and y_cal indices must match in order")
    n_cal = len(y_cal)
    rank = math.ceil((n_cal + 1) * (1 - alpha))
    if rank > n_cal:
        raise ValueError("calibration set is too small for finite intervals at this alpha")
    actual = np.asarray(y_cal, dtype=float)
    predicted_cal = np.asarray(fitted_model.predict(X_cal), dtype=float)
    predicted_test = np.asarray(fitted_model.predict(X_test), dtype=float)
    if (actual.ndim != 1 or predicted_cal.shape != (n_cal,) or
            predicted_test.shape != (len(X_test),) or
            not np.isfinite(actual).all() or not np.isfinite(predicted_cal).all() or
            not np.isfinite(predicted_test).all()):
        raise ValueError("actual and predicted values must be finite one-dimensional arrays")
    radius = float(np.sort(np.abs(actual - predicted_cal))[rank - 1])
    index = X_test.index if isinstance(X_test, (pd.DataFrame, pd.Series)) else None
    return pd.DataFrame({"prediction": predicted_test,
                         "lower": predicted_test - radius,
                         "upper": predicted_test + radius,
                         "width": np.full(len(X_test), 2 * radius)}, index=index)
