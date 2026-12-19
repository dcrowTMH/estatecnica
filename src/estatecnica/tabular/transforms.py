"""Input normalization and transformation helpers for tabular data."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   PowerTransformer, RobustScaler, StandardScaler)
from sklearn.utils.validation import check_is_fitted

from .missing import _normalize_missing_values, make_simple_imputer


def _numeric_input(X):
    if isinstance(X, pd.DataFrame):
        if X.empty or not X.columns.is_unique:
            raise ValueError("X must be a nonempty DataFrame with unique columns")
        names, index = list(X.columns), X.index
    else:
        names, index = None, None
    try:
        values = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain numeric values") from exc
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("X must be a finite two-dimensional numeric table")
    return values, names, index


class NumericInputValidator(TransformerMixin, BaseEstimator):
    """Check complete numeric inputs and optional Box–Cox positivity."""

    def __init__(self, positive=False):
        self.positive = positive

    def fit(self, X, y=None):
        values, names, _ = _numeric_input(X)
        if not isinstance(self.positive, bool):
            raise ValueError("positive must be Boolean")
        if self.positive and (values <= 0).any():
            raise ValueError("Box–Cox needs strictly positive values; use Yeo–Johnson for nonpositive data")
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(names if names is not None else
                                            [f"x{i}" for i in range(values.shape[1])], dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        values, names, _ = _numeric_input(X)
        if values.shape[1] != self.n_features_in_ or (names is not None and
                names != list(self.feature_names_in_)):
            raise ValueError("X columns must match fitted columns in order")
        if self.positive and (values <= 0).any():
            raise ValueError("Box–Cox needs strictly positive values; use Yeo–Johnson for nonpositive data")
        return X.copy() if isinstance(X, pd.DataFrame) else values

    def inverse_transform(self, X):
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        return self.feature_names_in_.copy()


class Log1pTransformer(TransformerMixin, BaseEstimator):
    """Apply a reversible log(1 + x + offset) transform columnwise."""

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, X, y=None):
        values, names, _ = _numeric_input(X)
        if not np.isscalar(self.offset) or not np.isfinite(self.offset):
            raise ValueError("offset must be finite")
        if (values + self.offset <= -1).any():
            raise ValueError("log1p needs every value plus offset greater than -1")
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(names if names is not None else
                                            [f"x{i}" for i in range(values.shape[1])], dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        values, names, index = _numeric_input(X)
        if values.shape[1] != self.n_features_in_ or (names is not None and
                names != list(self.feature_names_in_)):
            raise ValueError("X columns must match fitted columns in order")
        if (values + self.offset <= -1).any():
            raise ValueError("log1p needs every value plus offset greater than -1")
        result = np.log1p(values + self.offset)
        return pd.DataFrame(result, index=index, columns=names) if names is not None else result

    def inverse_transform(self, X):
        check_is_fitted(self, "n_features_in_")
        values, names, index = _numeric_input(X)
        if values.shape[1] != self.n_features_in_ or (names is not None and
                names != list(self.feature_names_in_)):
            raise ValueError("X columns must match fitted columns in order")
        result = np.expm1(values) - self.offset
        return pd.DataFrame(result, index=index, columns=names) if names is not None else result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        return self.feature_names_in_.copy()


def skewness_report(X: pd.DataFrame) -> pd.DataFrame:
    """Describe skewness and positivity without choosing a transform for users."""
    values, names, _ = _numeric_input(X)
    if names is None:
        raise ValueError("X must be a named numeric DataFrame")
    frame = pd.DataFrame(values, columns=names)
    result = pd.DataFrame(index=pd.Index(names, name="feature"))
    result["skewness"] = frame.skew().to_numpy()
    result["kurtosis"] = frame.kurt().to_numpy()
    result["minimum"] = frame.min().to_numpy()
    result["maximum"] = frame.max().to_numpy()
    result["strictly_positive"] = (frame.min() > 0).to_numpy()
    return result


def make_power_transformer(method="yeo-johnson", standardize=True) -> Pipeline:
    """Build an unfitted power transform with an explicit positivity check."""
    if method not in ("yeo-johnson", "box-cox") or not isinstance(standardize, bool):
        raise ValueError("method must be yeo-johnson or box-cox and standardize Boolean")
    return Pipeline([
        ("validate", NumericInputValidator(positive=method == "box-cox")),
        ("power", PowerTransformer(method=method, standardize=standardize)),
    ]).set_output(transform="pandas")


class NamedPCA(PCA):
    """PCA whose transformed columns are named PC1, PC2, and so on."""

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "components_")
        return np.asarray([f"PC{i + 1}" for i in range(self.n_components_)], dtype=object)


def make_pca_pipeline(n_components=0.95, scale=True, whiten=False,
                      random_state=42) -> Pipeline:
    """Build an unfitted PCA pipeline, scaling numeric features by default."""
    if not isinstance(scale, bool) or not isinstance(whiten, bool):
        raise ValueError("scale and whiten must be Boolean")
    return Pipeline([
        ("validate", NumericInputValidator()),
        ("scaler", StandardScaler() if scale else "passthrough"),
        ("pca", NamedPCA(n_components=n_components, whiten=whiten,
                         random_state=random_state, svd_solver="full")),
    ]).set_output(transform="pandas")


@dataclass(frozen=True)
class PCASummaryResult:
    """PCA variance, loadings, scores, and per-row diagnostics."""

    explained_variance_ratio: pd.Series
    cumulative_variance: pd.Series
    loadings: pd.DataFrame
    scores: pd.DataFrame
    hotelling_t2: pd.Series
    reconstruction_error: pd.Series


def pca_summary(pipeline: Pipeline, X: pd.DataFrame) -> PCASummaryResult:
    """Summarize a fitted ``make_pca_pipeline`` on supplied complete rows."""
    values, names, index = _numeric_input(X)
    if names is None or not isinstance(pipeline, Pipeline) or "pca" not in pipeline.named_steps:
        raise ValueError("supply a fitted PCA pipeline and named DataFrame")
    pca = pipeline.named_steps["pca"]
    check_is_fitted(pca, "components_")
    scores = pipeline.transform(X)
    if not isinstance(scores, pd.DataFrame):
        scores = pd.DataFrame(scores, index=index, columns=pca.get_feature_names_out())
    if (pca.explained_variance_ <= 0).any():
        raise ValueError("Hotelling T² needs positive retained component variance")
    component_scores = scores.to_numpy(dtype=float)
    t2 = ((component_scores ** 2).sum(axis=1) if pca.whiten else
          ((component_scores ** 2) / pca.explained_variance_).sum(axis=1))
    reconstructed = pipeline.inverse_transform(scores)
    if isinstance(reconstructed, pd.DataFrame):
        reconstructed = reconstructed.to_numpy(dtype=float)
    error = ((values - reconstructed) ** 2).sum(axis=1)
    component_names = list(scores.columns)
    variance_ratio = pd.Series(pca.explained_variance_ratio_, index=component_names,
                               name="explained_variance_ratio")
    loadings = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                            index=names, columns=component_names)
    return PCASummaryResult(
        variance_ratio, variance_ratio.cumsum().rename("cumulative_variance"),
        loadings, scores,
        pd.Series(t2, index=index, name="hotelling_t2"),
        pd.Series(error, index=index, name="reconstruction_error"),
    )


def make_tabular_preprocessor(numeric_features, categorical_features=(),
                              numeric_scaler="standard", power_transform=None) -> ColumnTransformer:
    """Build an unfitted mixed-type impute, transform, and encode pipeline."""
    numeric_features, categorical_features = list(numeric_features), list(categorical_features)
    if (not numeric_features and not categorical_features or
            len(set(numeric_features + categorical_features)) !=
            len(numeric_features + categorical_features)):
        raise ValueError("feature names must be nonempty and unique")
    if numeric_scaler not in ("standard", "robust", "none"):
        raise ValueError("numeric_scaler must be standard, robust, or none")
    if power_transform not in (None, "yeo-johnson", "box-cox"):
        raise ValueError("power_transform must be None, yeo-johnson, or box-cox")
    transformers = []
    if numeric_features:
        numeric_steps = [
            ("normalize", FunctionTransformer(_normalize_missing_values,
                                               feature_names_out="one-to-one")),
            ("impute", make_simple_imputer("median")),
        ]
        if power_transform is not None:
            numeric_steps.append(("power", make_power_transformer(power_transform,
                                                                    standardize=False)))
        scaler = (StandardScaler() if numeric_scaler == "standard" else
                  RobustScaler() if numeric_scaler == "robust" else "passthrough")
        numeric_steps.append(("scale", scaler))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_features))
    if categorical_features:
        categorical_steps = [
            ("normalize", FunctionTransformer(_normalize_missing_values,
                                               feature_names_out="one-to-one")),
            ("impute", make_simple_imputer("most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("categorical", Pipeline(categorical_steps),
                             categorical_features))
    return ColumnTransformer(transformers, remainder="drop",
                             verbose_feature_names_out=False).set_output(transform="pandas")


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
