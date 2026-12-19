"""Leakage-aware feature selection evaluation and grouped importance."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate
from sklearn.metrics import get_scorer


def grouped_permutation_importance(fitted_model, X, y, feature_groups=None,
                                   scoring=None, n_repeats=10, random_state=42,
                                   correlation_threshold=0.9) -> pd.DataFrame:
    """Shuffle correlated feature groups together on evaluation rows.

    ``fitted_model`` must already be fitted, and ``X, y`` should be held-out
    evaluation data. The correlation flag highlights ungrouped numeric pairs
    whose individual importance may be misleading.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if len(y) != len(X):
        raise ValueError("y must have one value per row")
    if not isinstance(n_repeats, int) or isinstance(n_repeats, bool) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer")
    if not 0 < correlation_threshold <= 1:
        raise ValueError("correlation_threshold must be in (0, 1]")
    groups = ({str(col): (col,) for col in X.columns} if feature_groups is None
              else {str(name): tuple(cols) for name, cols in feature_groups.items()})
    if not groups or any(not cols for cols in groups.values()):
        raise ValueError("feature_groups must contain nonempty groups")
    used = [col for cols in groups.values() for col in cols]
    if len(set(used)) != len(used) or any(col not in X for col in used):
        raise ValueError("feature groups must use distinct columns from X")
    for col in X.columns:
        if col not in used:
            groups[str(col)] = (col,)
    if scoring is None:
        score = lambda frame: fitted_model.score(frame, y)
    elif isinstance(scoring, str):
        scorer = get_scorer(scoring)
        score = lambda frame: scorer(fitted_model, frame, y)
    elif callable(scoring):
        score = lambda frame: scoring(fitted_model, frame, y)
    else:
        raise ValueError("scoring must be None, a scorer name, or a callable")
    baseline = float(score(X))
    if not np.isfinite(baseline):
        raise ValueError("baseline score must be finite")
    correlations = X.select_dtypes(include="number").corr().abs()
    generator = np.random.default_rng(random_state)
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            changed = X.copy()
            changed.loc[:, list(cols)] = X.iloc[generator.permutation(len(X))][list(cols)].to_numpy()
            value = float(score(changed))
            if not np.isfinite(value):
                raise ValueError("permuted score must be finite")
            drops.append(baseline - value)
        outside = [col for col in correlations if col not in cols]
        inside = [col for col in cols if col in correlations]
        cross_corr = (correlations.loc[inside, outside].to_numpy().max()
                      if inside and outside else 0.0)
        rows.append({"group": name, "features": cols,
                     "importance_mean": float(np.mean(drops)),
                     "importance_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
                     "correlated_outside_group": bool(cross_corr >= correlation_threshold)})
    return pd.DataFrame(rows)


def nested_selection_scores(estimator, param_grid, X, y, inner_cv=3, outer_cv=5,
                            scoring=None, task="regression", random_state=42) -> pd.DataFrame:
    """Evaluate tuning and feature selection inside each outer training fold.

    Put any feature selector and preprocessing inside ``estimator`` (usually
    a Pipeline). Outer fold scores estimate predictive performance; they do
    not make post-selection coefficient p-values valid.
    """
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")
    for name, count in (("inner_cv", inner_cv), ("outer_cv", outer_cv)):
        if not isinstance(count, int) or isinstance(count, bool) or count < 2:
            raise ValueError(f"{name} must be an integer of at least 2")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")
    splitter = StratifiedKFold if task == "classification" else KFold
    inner = splitter(n_splits=inner_cv, shuffle=True, random_state=random_state)
    outer = splitter(n_splits=outer_cv, shuffle=True, random_state=random_state + 1)
    search = GridSearchCV(estimator, param_grid, cv=inner, scoring=scoring,
                          error_score="raise")
    result = cross_validate(search, X, y, cv=outer, scoring=scoring,
                            return_estimator=True, error_score="raise")
    return pd.DataFrame({"fold": np.arange(1, outer_cv + 1),
                         "outer_score": result["test_score"],
                         "best_params": [fit.best_params_ for fit in result["estimator"]]})
