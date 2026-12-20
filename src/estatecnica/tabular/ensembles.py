"""Unfitted tree and ensemble pipelines with training-fold diagnostics."""

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .validation import _regression_folds, _validation_folds


def _finite_number(value, name, positive=False):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}") from exc
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.number))
            or not np.isfinite(number) or (number <= 0 if positive else number < 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")


def _tree_options(max_depth, min_samples_leaf, ccp_alpha):
    if (max_depth is not None and
            (not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1)):
        raise ValueError("max_depth must be None or a positive integer")
    if (not isinstance(min_samples_leaf, int) or isinstance(min_samples_leaf, bool)
            or min_samples_leaf < 1):
        raise ValueError("min_samples_leaf must be a positive integer")
    _finite_number(ccp_alpha, "ccp_alpha")


def make_decision_tree_regressor(max_depth=None, min_samples_leaf=5,
                                 ccp_alpha=0.0, random_state=42) -> Pipeline:
    """Return an unfitted regression tree with optional complexity pruning."""
    _tree_options(max_depth, min_samples_leaf, ccp_alpha)
    return Pipeline([("model", DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha, random_state=random_state))])


def make_decision_tree_classifier(max_depth=None, min_samples_leaf=5,
                                  ccp_alpha=0.0, class_weight=None,
                                  random_state=42) -> Pipeline:
    """Return an unfitted classification tree with optional pruning."""
    _tree_options(max_depth, min_samples_leaf, ccp_alpha)
    return Pipeline([("model", DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha, class_weight=class_weight,
        random_state=random_state))])


def _forest_options(n_estimators, max_depth, min_samples_leaf):
    _tree_options(max_depth, min_samples_leaf, 0.0)
    if not isinstance(n_estimators, int) or isinstance(n_estimators, bool) or n_estimators < 1:
        raise ValueError("n_estimators must be a positive integer")


def make_random_forest_regressor(n_estimators=200, max_depth=None,
                                 min_samples_leaf=2, max_features="sqrt",
                                 oob_score=True, random_state=42) -> Pipeline:
    """Return an unfitted random forest regressor without scaling."""
    _forest_options(n_estimators, max_depth, min_samples_leaf)
    return Pipeline([("model", RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        oob_score=oob_score, random_state=random_state))])


def make_random_forest_classifier(n_estimators=200, max_depth=None,
                                  min_samples_leaf=2, max_features="sqrt",
                                  class_weight=None, oob_score=True,
                                  random_state=42) -> Pipeline:
    """Return an unfitted random forest classifier without scaling."""
    _forest_options(n_estimators, max_depth, min_samples_leaf)
    return Pipeline([("model", RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        class_weight=class_weight, oob_score=oob_score,
        random_state=random_state))])


def _boost_options(max_iter, learning_rate, max_leaf_nodes,
                   min_samples_leaf, l2_regularization):
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    _finite_number(learning_rate, "learning_rate", positive=True)
    if (not isinstance(max_leaf_nodes, int) or isinstance(max_leaf_nodes, bool)
            or max_leaf_nodes < 2):
        raise ValueError("max_leaf_nodes must be an integer of at least 2")
    if (not isinstance(min_samples_leaf, int) or isinstance(min_samples_leaf, bool)
            or min_samples_leaf < 1):
        raise ValueError("min_samples_leaf must be a positive integer")
    _finite_number(l2_regularization, "l2_regularization")


def make_hist_gbdt_regressor(max_iter=200, learning_rate=0.05,
                             max_leaf_nodes=31, min_samples_leaf=20,
                             l2_regularization=0.0, random_state=42) -> Pipeline:
    """Return histogram boosting with native numeric NaN handling."""
    _boost_options(max_iter, learning_rate, max_leaf_nodes,
                   min_samples_leaf, l2_regularization)
    return Pipeline([("model", HistGradientBoostingRegressor(
        max_iter=max_iter, learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        random_state=random_state))])


def make_hist_gbdt_classifier(max_iter=200, learning_rate=0.05,
                              max_leaf_nodes=31, min_samples_leaf=20,
                              l2_regularization=0.0, class_weight=None,
                              random_state=42) -> Pipeline:
    """Return histogram boosting with native numeric NaN handling."""
    _boost_options(max_iter, learning_rate, max_leaf_nodes,
                   min_samples_leaf, l2_regularization)
    return Pipeline([("model", HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        class_weight=class_weight, random_state=random_state))])


def tree_depth_scores(X, y, depths, task="regression", cv=5,
                      random_state=42, groups=None) -> pd.DataFrame:
    """Compare tree depths using reusable training-only CV folds.

    Regression reports positive RMSE (lower is better); classification reports
    balanced accuracy (higher is better). Preprocess inside a pipeline when
    predictors need imputation or encoding.
    """
    if task not in ("regression", "classification"):
        raise ValueError("task must be regression or classification")
    try:
        candidates = list(depths)
    except TypeError as exc:
        raise ValueError("depths must contain distinct positive integers") from exc
    if not candidates or any(not isinstance(depth, int) or isinstance(depth, bool)
                             or depth < 1 for depth in candidates) or len(set(candidates)) != len(candidates):
        raise ValueError("depths must contain distinct positive integers")
    folds = (_regression_folds(X, y, cv, groups, random_state) if task == "regression"
             else _validation_folds(X, y, cv, groups, random_state))
    scoring = ("neg_root_mean_squared_error" if task == "regression"
               else "balanced_accuracy")
    builder = (make_decision_tree_regressor if task == "regression"
               else make_decision_tree_classifier)
    rows = []
    for depth in candidates:
        scores = cross_validate(builder(max_depth=depth), X, y, cv=folds,
                                scoring=scoring, return_train_score=True,
                                error_score="raise")
        sign = -1 if task == "regression" else 1
        validation = sign * scores["test_score"]
        train = sign * scores["train_score"]
        rows.append({"max_depth": depth, "score_name": "rmse" if task == "regression" else "balanced_accuracy",
                     "train_mean": float(train.mean()),
                     "validation_mean": float(validation.mean()),
                     "validation_std": float(validation.std(ddof=1))})
    return pd.DataFrame(rows)
