"""Input normalization and transformation helpers for tabular data."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TrendDetrender(TransformerMixin, BaseEstimator):
    """Subtract a fitted polynomial trend using a stable explicit time axis.

    Supply a numeric ``time_col`` or use a ``DatetimeIndex``. Datetime values
    are measured in days from the first training timestamp. Later chunks use
    that same origin; no time position is restarted during ``transform``.
    """

    def __init__(self, degree=1, time_col=None, value_cols=None):
        self.degree = degree
        self.time_col = time_col
        self.value_cols = value_cols

    def _coordinate(self, X, fitting=False):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError("X must be a nonempty DataFrame with unique columns")
        if self.time_col is None:
            index = X.index
            if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
                raise ValueError("X needs a DatetimeIndex or a numeric time_col")
            if fitting:
                self.origin_ = index[0]
            try:
                coordinate = (index - self.origin_) / pd.Timedelta(days=1)
            except (TypeError, ValueError) as exc:
                raise ValueError("X index and fitted origin need compatible time zones") from exc
        else:
            if self.time_col not in X:
                raise ValueError("time_col is missing from X")
            try:
                coordinate = X[self.time_col].to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("time_col must be numeric") from exc
        coordinate = np.asarray(coordinate, dtype=float)
        if not np.isfinite(coordinate).all() or len(np.unique(coordinate)) != len(coordinate) or np.any(np.diff(coordinate) <= 0):
            raise ValueError("time coordinates must be finite, unique, and increasing")
        return coordinate

    def fit(self, X, y=None):
        if not isinstance(self.degree, int) or isinstance(self.degree, bool) or self.degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        coordinate = self._coordinate(X, fitting=True)
        if len(coordinate) <= self.degree:
            raise ValueError("need more observations than polynomial degree")
        names = (list(X.columns.drop(self.time_col)) if self.time_col is not None
                 else list(X.columns)) if self.value_cols is None else list(self.value_cols)
        if not names or len(set(names)) != len(names) or any(name not in X or name == self.time_col for name in names):
            raise ValueError("value_cols must name distinct non-time columns")
        try:
            values = X[names].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("value columns must be numeric") from exc
        if not np.isfinite(values).all():
            raise ValueError("value columns must be finite")
        self.value_cols_ = names
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.coefficients_ = np.polynomial.polynomial.polyfit(coordinate, values, self.degree)
        return self

    def _apply(self, X, sign):
        check_is_fitted(self, "coefficients_")
        coordinate = self._coordinate(X)
        if not np.array_equal(X.columns, self.feature_names_in_):
            raise ValueError("X columns must match fit columns in the same order")
        result = X.copy()
        try:
            values = result[self.value_cols_].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("value columns must be numeric") from exc
        if not np.isfinite(values).all():
            raise ValueError("value columns must be finite")
        trend = np.polynomial.polynomial.polyval(coordinate, self.coefficients_).T
        adjusted = values + sign * trend
        for position, name in enumerate(self.value_cols_):
            result[name] = adjusted[:, position]
        return result

    def transform(self, X):
        """Subtract the fitted trend from selected value columns."""
        return self._apply(X, -1)

    def inverse_transform(self, X):
        """Restore the fitted trend to selected value columns."""
        return self._apply(X, 1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "coefficients_")
        return self.feature_names_in_.copy()
