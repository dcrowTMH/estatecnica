"""Reproducible splits and validation scores for independent classification rows."""

from typing import Any, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split

from .regression import regression_metrics


class RegressionSplit(NamedTuple):
    """Training, optional validation, and untouched test partitions."""

    X_train: Any
    X_validation: Any
    X_test: Any
    y_train: Any
    y_validation: Any
    y_test: Any


def _check_regression_rows(X, y):
    if len(X) != len(y) or len(X) < 2:
        raise ValueError("X and y must have matching rows and at least two observations")
    if isinstance(X, (pd.DataFrame, pd.Series)) and isinstance(y, pd.Series):
        if not X.index.equals(y.index):
            raise ValueError("X and y pandas indices must match in the same order")
    values = np.asarray(y, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("y must be a finite one-dimensional numeric vector")


def split_regression_data(X, y, test_size=0.2, validation_size=None,
                          random_state=42) -> RegressionSplit:
    """Randomly split independent rows; sizes refer to the full dataset."""
    _check_regression_rows(X, y)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if validation_size is not None and not 0 < validation_size < 1 - test_size:
        raise ValueError("validation_size must leave training rows")
    try:
        X_dev, X_test, y_dev, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state)
        if validation_size is None:
            return RegressionSplit(X_dev, None, X_test, y_dev, None, y_test)
        X_train, X_val, y_train, y_val = train_test_split(
            X_dev, y_dev, test_size=validation_size / (1 - test_size),
            random_state=random_state)
    except ValueError as exc:
        raise ValueError(f"split sizes need more rows: {exc}") from exc
    return RegressionSplit(X_train, X_val, X_test, y_train, y_val, y_test)


def _regression_folds(X, y, cv, groups, random_state):
    _check_regression_rows(X, y)
    if groups is not None and len(groups) != len(X):
        raise ValueError("groups must match X rows")
    if isinstance(cv, int) and not isinstance(cv, bool):
        if cv < 2 or cv > len(X):
            raise ValueError("cv must be between 2 and the row count")
        if groups is not None:
            raise ValueError("groups require a group-aware CV splitter")
        splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    elif hasattr(cv, "split"):
        splitter = cv
    else:
        raise ValueError("cv must be an integer or a splitter with a split method")
    folds = list(splitter.split(X, y, groups))
    if len(folds) < 2:
        raise ValueError("cv must produce at least two folds")
    return folds


def cross_validate_regressor(model, X, y, cv=5, random_state=42,
                             scoring=None, groups=None) -> pd.DataFrame:
    """Score fresh estimators on each training-data fold."""
    folds = _regression_folds(X, y, cv, groups, random_state)
    metrics = ({"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error",
                "r2": "r2"} if scoring is None else _scoring_map(scoring))
    scores = cross_validate(model, X, y, cv=folds, scoring=metrics, error_score="raise")
    result = pd.DataFrame({"fold": np.arange(1, len(folds) + 1),
                           "n_train": [len(train) for train, _ in folds],
                           "n_validation": [len(val) for _, val in folds]})
    for name in metrics:
        values = scores[f"test_{name}"]
        result[name] = -values if scoring is None and name in ("rmse", "mae") else values
    return result


def compare_regressors_on_validation(models: Mapping[str, Any], X_train, y_train,
                                     X_validation, y_validation) -> pd.DataFrame:
    """Fit model clones on training rows and score a separate validation set."""
    if not models:
        raise ValueError("models must contain at least one named estimator")
    _check_regression_rows(X_train, y_train)
    _check_regression_rows(X_validation, y_validation)
    rows = []
    for name, model in models.items():
        row = {"model": name, "status": "ok", "error": None}
        try:
            prediction = clone(model).fit(X_train, y_train).predict(X_validation)
            scores = regression_metrics(y_validation, prediction)
            row.update({metric: scores[metric] for metric in ("rmse", "mae", "r2")})
        except (ValueError, RuntimeError) as exc:
            row.update(status="failed", error=str(exc).splitlines()[0],
                       rmse=float("nan"), mae=float("nan"), r2=float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


class ClassificationSplit(NamedTuple):
    """Training, optional validation, and untouched test partitions."""

    X_train: Any
    X_validation: Any
    X_test: Any
    y_train: Any
    y_validation: Any
    y_test: Any


def _check_labels(X, y):
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != len(X):
        raise ValueError("y must contain one label for each row of X")
    if isinstance(X, (pd.DataFrame, pd.Series)) and isinstance(y, pd.Series):
        if not X.index.equals(y.index):
            raise ValueError("X and y pandas indices must match in the same order")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError("classification requires at least two classes")
    return counts


def _validation_folds(X, y, cv=5, groups=None, random_state=42):
    """Materialize reusable fold indices for integer or caller-supplied CV."""
    _check_labels(X, y)
    if groups is not None and len(groups) != len(X):
        raise ValueError("groups must contain one value for each row of X")
    if isinstance(cv, int):
        if groups is not None:
            raise ValueError("groups require a group-aware CV splitter")
        splitter = stratified_folds(X, y, cv=cv, random_state=random_state)
    elif hasattr(cv, "split"):
        splitter = cv
    else:
        raise ValueError("cv must be an integer or a splitter with a split method")
    folds = list(splitter.split(X, y, groups))
    if len(folds) < 2:
        raise ValueError("cv must produce at least two folds")
    return folds


def _scoring_map(scoring):
    """Normalize scikit-learn scoring names to stable output columns."""
    if scoring is None:
        return {"balanced_accuracy": "balanced_accuracy", "macro_f1": "f1_macro"}
    if isinstance(scoring, str) and scoring:
        return {scoring: scoring}
    if isinstance(scoring, Mapping) and scoring and all(
        isinstance(name, str) and name for name in scoring
    ):
        return dict(scoring)
    raise ValueError("scoring must be a nonempty scorer name or named scorer mapping")


def stratified_folds(X, y, cv: int = 5, random_state: int = 42):
    """Return shuffled stratified folds after checking class counts."""
    if not isinstance(cv, int) or isinstance(cv, bool) or cv < 2:
        raise ValueError("cv must be an integer of at least 2")
    counts = _check_labels(X, y)
    if counts.min() < cv:
        raise ValueError("each class needs at least cv observations")
    return StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)


def split_classification_data(
    X, y, test_size: float = 0.2, validation_size: Optional[float] = None,
    random_state: int = 42,
) -> ClassificationSplit:
    """Stratify independent rows into train/test or train/validation/test.

    Both sizes are fractions of the full dataset. Original pandas indices and
    types are retained; no model or preprocessing step is fitted.
    """
    _check_labels(X, y)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if validation_size is not None and not 0 < validation_size < 1 - test_size:
        raise ValueError("validation_size must be positive and leave training rows")
    try:
        X_dev, X_test, y_dev, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        if validation_size is None:
            return ClassificationSplit(X_dev, None, X_test, y_dev, None, y_test)
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_dev, y_dev, test_size=validation_size / (1 - test_size),
            stratify=y_dev, random_state=random_state,
        )
    except ValueError as exc:
        raise ValueError(f"stratified split needs more rows per class: {exc}") from exc
    return ClassificationSplit(
        X_train, X_validation, X_test, y_train, y_validation, y_test
    )


def cross_validate_classifier(
    model, X, y, cv=5, random_state: int = 42, scoring=None, groups=None
) -> pd.DataFrame:
    """Return named scores and sample counts for each training-data fold."""
    folds = _validation_folds(X, y, cv=cv, groups=groups, random_state=random_state)
    metrics = _scoring_map(scoring)
    sizes = [(len(train), len(validation)) for train, validation in folds]
    scores = cross_validate(
        model, X, y, cv=folds,
        scoring=metrics,
        error_score="raise",
    )
    columns = {
        "fold": np.arange(1, len(folds) + 1),
        "n_train": [train for train, _ in sizes],
        "n_validation": [validation for _, validation in sizes],
    }
    columns.update({name: scores[f"test_{name}"] for name in metrics})
    return pd.DataFrame(columns)


def compare_classifiers_on_validation(
    models: Mapping[str, Any], X_train, y_train, X_validation, y_validation
) -> pd.DataFrame:
    """Fit fresh model clones on training data and score a separate validation set."""
    if not models:
        raise ValueError("models must contain at least one named estimator")
    _check_labels(X_train, y_train)
    _check_labels(X_validation, y_validation)
    rows = []
    for name, model in models.items():
        row = {"model": name, "status": "ok", "error": None}
        try:
            predictions = clone(model).fit(X_train, y_train).predict(X_validation)
            row["balanced_accuracy"] = float(balanced_accuracy_score(y_validation, predictions))
            row["macro_f1"] = float(f1_score(y_validation, predictions, average="macro", zero_division=0))
        except (ValueError, RuntimeError) as exc:
            row.update(status="failed", error=str(exc).splitlines()[0],
                       balanced_accuracy=float("nan"), macro_f1=float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)
