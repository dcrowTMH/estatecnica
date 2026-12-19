"""Descriptive associations between missingness and observed features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted
from statsmodels.stats.multitest import multipletests


def _frame(X):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    numeric = X.select_dtypes(include="number")
    if not numeric.empty and np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("observed numeric values must be finite")
    return X


@dataclass(frozen=True)
class CompleteCaseResult:
    """Row retention and observed numeric feature shifts after deletion."""

    total_rows: int
    retained_rows: int
    dropped_rows: int
    retention_rate: float
    feature_shift: pd.DataFrame


def missing_summary(X: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-column missingness and observed cardinality."""
    frame = _frame(X)
    result = pd.DataFrame(index=pd.Index(frame.columns.to_list(), name="feature"))
    result["missing_count"] = frame.isna().sum().to_numpy()
    result["missing_fraction"] = result["missing_count"] / len(frame)
    result["non_null_count"] = frame.notna().sum().to_numpy()
    result["unique_non_null"] = frame.nunique(dropna=True).to_numpy()
    result["dtype"] = [str(dtype) for dtype in frame.dtypes]
    return result


def missing_correlation(X: pd.DataFrame) -> pd.DataFrame:
    """Correlate missingness indicators; constant indicators yield NaN."""
    frame = _frame(X)
    return frame.isna().astype(float).corr()


def complete_case_report(X: pd.DataFrame, y=None) -> CompleteCaseResult:
    """Report listwise-deletion retention and observed numeric mean shifts."""
    frame = _frame(X)
    keep = frame.notna().all(axis=1)
    if y is not None:
        target = pd.Series(y, index=frame.index) if not isinstance(y, pd.Series) else y
        if len(target) != len(frame) or not target.index.equals(frame.index):
            raise ValueError("y must have the same index and length as X")
        keep &= target.notna()
    numeric = frame.select_dtypes(include="number")
    rows = []
    for name in numeric:
        retained = numeric.loc[keep, name].dropna()
        dropped = numeric.loc[~keep, name].dropna()
        mean_retained = retained.mean() if len(retained) else np.nan
        mean_dropped = dropped.mean() if len(dropped) else np.nan
        pooled = numeric[name].std(ddof=1)
        standardized = ((mean_retained - mean_dropped) / pooled if
                        len(retained) and len(dropped) and np.isfinite(pooled) and pooled > 0
                        else np.nan)
        rows.append((name, len(retained), len(dropped), mean_retained,
                     mean_dropped, standardized))
    shifts = pd.DataFrame(rows, columns=["feature", "n_retained_observed",
                                         "n_dropped_observed", "mean_retained",
                                         "mean_dropped", "standardized_mean_difference"])
    return CompleteCaseResult(len(frame), int(keep.sum()), int((~keep).sum()),
                              float(keep.mean()), shifts.set_index("feature"))


def add_missing_indicators(X: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Append Boolean flags for selected columns without changing values."""
    frame = _frame(X)
    names = list(frame.columns if columns is None else columns)
    if len(set(names)) != len(names) or any(name not in frame for name in names):
        raise ValueError("columns must uniquely name columns in X")
    generated = [f"{name}_missing" for name in names]
    if any(name in frame for name in generated) or len(set(generated)) != len(generated):
        raise ValueError("missing indicator names conflict with existing columns")
    result = frame.copy()
    for name, generated_name in zip(names, generated):
        result[generated_name] = frame[name].isna()
    return result


def make_simple_imputer(strategy="median", add_indicator=False, fill_value=None):
    """Build an unfitted sklearn imputer; fit it inside a training pipeline."""
    if strategy not in ("mean", "median", "most_frequent", "constant"):
        raise ValueError("unsupported simple imputation strategy")
    if not isinstance(add_indicator, bool):
        raise ValueError("add_indicator must be Boolean")
    return SimpleImputer(strategy=strategy, fill_value=fill_value,
                         add_indicator=add_indicator, keep_empty_features=True).set_output(
                             transform="pandas")


def _normalize_missing_values(X):
    """Map pandas missing sentinels, including None, to numpy NaN."""
    frame = pd.DataFrame(X).copy()
    return frame.where(frame.notna(), np.nan)


def make_tabular_imputer(numeric_cols, categorical_cols=(), numeric_strategy="median",
                         categorical_strategy="most_frequent", add_indicator=False):
    """Build an unfitted mixed-type ColumnTransformer imputer."""
    numeric_cols, categorical_cols = list(numeric_cols), list(categorical_cols)
    if (not numeric_cols and not categorical_cols or
            len(set(numeric_cols + categorical_cols)) != len(numeric_cols + categorical_cols)):
        raise ValueError("feature names must be nonempty and unique across column groups")
    if numeric_strategy not in ("mean", "median", "most_frequent", "constant"):
        raise ValueError("unsupported numeric strategy")
    if categorical_strategy not in ("most_frequent", "constant"):
        raise ValueError("unsupported categorical strategy")
    transformers = []
    if numeric_cols:
        numeric = Pipeline([
            ("normalize", FunctionTransformer(_normalize_missing_values,
                                               feature_names_out="one-to-one")),
            ("impute", make_simple_imputer(numeric_strategy, add_indicator)),
        ])
        transformers.append(("numeric", numeric, numeric_cols))
    if categorical_cols:
        categorical = Pipeline([
            ("normalize", FunctionTransformer(_normalize_missing_values,
                                               feature_names_out="one-to-one")),
            ("impute", make_simple_imputer(categorical_strategy, add_indicator)),
        ])
        transformers.append(("categorical", categorical, categorical_cols))
    return ColumnTransformer(transformers, remainder="drop",
                             verbose_feature_names_out=False).set_output(transform="pandas")


class GroupImputer(TransformerMixin, BaseEstimator):
    """Fill values from training-group summaries, falling back to global values."""

    def __init__(self, group_col, strategy="median", add_indicator=False):
        self.group_col = group_col
        self.strategy = strategy
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        frame = _frame(X)
        if self.group_col not in frame or self.strategy not in ("mean", "median", "most_frequent"):
            raise ValueError("group_col must exist and strategy must be mean, median, or most_frequent")
        if not isinstance(self.add_indicator, bool):
            raise ValueError("add_indicator must be Boolean")
        names = [name for name in frame if name != self.group_col]
        if not names:
            raise ValueError("at least one value column is required")
        if self.strategy in ("mean", "median") and any(not pd.api.types.is_numeric_dtype(frame[name]) for name in names):
            raise ValueError("mean and median group imputation require numeric value columns")
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.value_cols_ = names
        self.global_ = {}
        self.group_values_ = {}
        for name in names:
            values = frame[name].dropna()
            if values.empty:
                raise ValueError(f"{name} has no observed training value")
            summary = (values.mean() if self.strategy == "mean" else
                       values.median() if self.strategy == "median" else values.mode().iloc[0])
            self.global_[name] = summary
            group_map = {}
            for group, part in frame.groupby(self.group_col, dropna=True):
                observed = part[name].dropna()
                if not observed.empty:
                    group_map[group] = (observed.mean() if self.strategy == "mean" else
                                       observed.median() if self.strategy == "median" else
                                       observed.mode().iloc[0])
            self.group_values_[name] = group_map
        return self

    def transform(self, X):
        check_is_fitted(self, "global_")
        frame = _frame(X)
        if list(frame.columns) != list(self.feature_names_in_):
            raise ValueError("X columns must match fitted columns in order")
        result = frame.copy()
        if self.add_indicator:
            result = add_missing_indicators(result, self.value_cols_)
        for name in self.value_cols_:
            fallback = frame[self.group_col].map(self.group_values_[name]).fillna(self.global_[name])
            if isinstance(result[name].dtype, pd.CategoricalDtype):
                result[name] = result[name].astype(object)
            result[name] = result[name].fillna(fallback)
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "global_")
        names = list(self.feature_names_in_)
        if self.add_indicator:
            names += [f"{name}_missing" for name in self.value_cols_]
        return np.asarray(names, dtype=object)


class ScaledKNNImputer(TransformerMixin, BaseEstimator):
    """Find neighbors in scaled space and return values in original units."""

    def __init__(self, n_neighbors=5, weights="distance", scale=True,
                 add_indicator=False):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.scale = scale
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        frame = _frame(X)
        if not all(pd.api.types.is_numeric_dtype(frame[name]) for name in frame):
            raise ValueError("KNN imputation requires numeric columns")
        if frame.isna().all().any():
            raise ValueError("KNN imputation needs an observed training value in each column")
        if not isinstance(self.scale, bool) or not isinstance(self.add_indicator, bool):
            raise ValueError("scale and add_indicator must be Boolean")
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.scaler_ = StandardScaler().fit(frame) if self.scale else None
        scaled = (self.scaler_.transform(frame) if self.scaler_ is not None else
                  frame.to_numpy(dtype=float, na_value=np.nan))
        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors, weights=self.weights,
                                   keep_empty_features=True).fit(scaled)
        return self

    def transform(self, X):
        check_is_fitted(self, "imputer_")
        frame = _frame(X)
        if list(frame.columns) != list(self.feature_names_in_):
            raise ValueError("X columns must match fitted columns in order")
        scaled = (self.scaler_.transform(frame) if self.scaler_ is not None else
                  frame.to_numpy(dtype=float, na_value=np.nan))
        values = self.imputer_.transform(scaled)
        if self.scaler_ is not None:
            values = self.scaler_.inverse_transform(values)
        result = pd.DataFrame(values, index=frame.index, columns=frame.columns)
        if self.add_indicator:
            result = add_missing_indicators(frame, frame.columns).drop(columns=frame.columns).join(result)
            result = result[list(frame.columns) + [f"{name}_missing" for name in frame.columns]]
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "imputer_")
        names = list(self.feature_names_in_)
        if self.add_indicator:
            names += [f"{name}_missing" for name in names]
        return np.asarray(names, dtype=object)


def make_knn_imputer(n_neighbors=5, weights="distance", scale=True,
                     add_indicator=False):
    """Return an unfitted numeric KNN imputer with optional scaled distance."""
    return ScaledKNNImputer(n_neighbors, weights, scale, add_indicator)


def make_iterative_imputer(estimator=None, max_iter=10, sample_posterior=False,
                           add_indicator=False, random_state=42):
    """Build an unfitted numeric IterativeImputer for the installed sklearn."""
    try:
        from sklearn.impute import IterativeImputer
    except ImportError:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
    return IterativeImputer(estimator=estimator, max_iter=max_iter,
                            sample_posterior=sample_posterior,
                            add_indicator=add_indicator, random_state=random_state,
                            keep_empty_features=True).set_output(transform="pandas")


def compare_imputation_pipelines(imputers, estimator, X, y, cv=5,
                                 scoring=None, groups=None) -> pd.DataFrame:
    """Evaluate imputer choices inside CV folds using a cloned estimator.

    Pass ``'passthrough'`` as an imputer for a missing-native estimator. When
    observations share groups, pass both ``groups`` and an explicit group-aware
    CV splitter. The score direction follows sklearn's ``scoring`` convention.
    """
    frame = _frame(X)
    if not isinstance(imputers, dict) or not imputers:
        raise ValueError("imputers must be a nonempty name-to-transformer mapping")
    target = pd.Series(y, index=frame.index) if not isinstance(y, pd.Series) else y
    if len(target) != len(frame) or not target.index.equals(frame.index) or target.isna().any():
        raise ValueError("y must be complete and aligned with X")
    if groups is not None:
        if isinstance(cv, int):
            raise ValueError("groups require an explicit group-aware CV splitter")
        if len(groups) != len(frame):
            raise ValueError("groups must match X rows")
        if isinstance(groups, pd.Series) and not groups.index.equals(frame.index):
            raise ValueError("groups must have the same index as X")
    rows = []
    for name, imputer in imputers.items():
        if not isinstance(name, str) or not name:
            raise ValueError("imputer names must be nonempty strings")
        try:
            step = imputer if imputer == "passthrough" else clone(imputer)
            model = Pipeline([("imputer", step), ("estimator", clone(estimator))])
            scores = cross_val_score(model, frame, target, cv=cv, scoring=scoring,
                                     groups=groups, error_score="raise")
            rows.append({"imputer": name, "status": "ok", "score_mean": float(scores.mean()),
                         "score_std": float(scores.std()), "n_folds": len(scores), "error": None})
        except (ValueError, TypeError, RuntimeError) as exc:
            rows.append({"imputer": name, "status": "failed", "score_mean": np.nan,
                         "score_std": np.nan, "n_folds": 0, "error": str(exc)})
    return pd.DataFrame(rows).set_index("imputer")

def missingness_associations(X: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Test whether target missingness is associated with observed features.

    These tests may challenge MCAR, but cannot distinguish MAR from MNAR.
    Rows where a comparison feature is missing are omitted for that feature.
    P-values are exploratory and Holm-adjusted across testable features.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if target_col not in X:
        raise ValueError("target_col must be a column of X")
    target_missing = X[target_col].isna()
    if target_missing.nunique() != 2:
        raise ValueError("target_col needs both missing and observed rows")

    rows = []
    for name in X.columns.drop(target_col):
        feature = X[name]
        valid = feature.notna()
        groups = target_missing[valid]
        row = {"feature": name, "test": None, "n_missing_target": int(groups.sum()),
               "n_observed_target": int((~groups).sum()), "p_value": np.nan,
               "p_value_holm": np.nan, "status": "insufficient_data"}
        if groups.nunique() != 2:
            rows.append(row)
            continue
        observed = feature[valid]
        if pd.api.types.is_numeric_dtype(observed) and not pd.api.types.is_bool_dtype(observed):
            values = pd.to_numeric(observed, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must contain finite values when observed")
            first, second = values[groups.to_numpy()], values[~groups.to_numpy()]
            row["test"] = "welch"
            if min(len(first), len(second)) >= 2 and (np.var(first) > 0 or np.var(second) > 0):
                row["p_value"] = float(ttest_ind(first, second, equal_var=False).pvalue)
                row["status"] = "ok"
        else:
            table = pd.crosstab(observed, groups)
            row["test"] = "chi_square"
            if table.shape[0] >= 2 and table.shape[1] == 2:
                _, p_value, _, expected = chi2_contingency(table, correction=False)
                row["p_value"] = float(p_value)
                row["status"] = "sparse_expected_counts" if (expected < 5).any() else "ok"
        rows.append(row)

    result = pd.DataFrame(rows, columns=["feature", "test", "n_missing_target",
                                         "n_observed_target", "p_value",
                                         "p_value_holm", "status"])
    if not result.empty:
        testable = result["p_value"].notna()
        if testable.any():
            result.loc[testable, "p_value_holm"] = multipletests(
                result.loc[testable, "p_value"], method="holm"
            )[1]
    return result
