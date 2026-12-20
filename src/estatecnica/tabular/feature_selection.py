"""Leakage-aware feature selection evaluation and grouped importance."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .validation import _regression_folds


@dataclass(frozen=True)
class RegularizationPathResult:
    """Training-only CV errors, full-training coefficients, and chosen penalties."""

    scores: pd.DataFrame
    coefficients: pd.DataFrame
    best_alpha: float
    alpha_1se: float
    model: str


def _regularized_pipeline(estimator, scale):
    if not isinstance(scale, bool):
        raise ValueError("scale must be Boolean")
    return Pipeline([("scale", StandardScaler() if scale else "passthrough"),
                     ("model", estimator)])


def _check_alpha(alpha):
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be a positive finite number") from exc
    if isinstance(alpha, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError("alpha must be a positive finite number")


def make_ridge_regressor(alpha=1.0, scale=True) -> Pipeline:
    """Build a Ridge predictor with training-fitted scaling by default."""
    _check_alpha(alpha)
    return _regularized_pipeline(Ridge(alpha=float(alpha)), scale)


def make_lasso_regressor(alpha=1.0, scale=True, max_iter=5000) -> Pipeline:
    """Build a Lasso predictor with training-fitted scaling by default."""
    _check_alpha(alpha)
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    return _regularized_pipeline(Lasso(alpha=float(alpha), max_iter=max_iter), scale)


def make_elasticnet_regressor(alpha=1.0, l1_ratio=0.5, scale=True,
                              max_iter=5000) -> Pipeline:
    """Build an Elastic Net predictor with training-fitted scaling by default."""
    _check_alpha(alpha)
    try:
        ratio = float(l1_ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError("l1_ratio must be in (0, 1]") from exc
    if isinstance(l1_ratio, bool) or not np.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("l1_ratio must be in (0, 1]")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    return _regularized_pipeline(ElasticNet(alpha=float(alpha),
                                             l1_ratio=float(l1_ratio),
                                             max_iter=max_iter), scale)


def regularization_path_scores(X: pd.DataFrame, y, model="lasso", alphas=None,
                               l1_ratio=0.5, cv=5, random_state=42,
                               scale=True) -> RegularizationPathResult:
    """Tune a numeric linear predictor on training rows using fold-local scaling.

    ``validation_mean`` is RMSE (lower is better). ``alpha_1se`` is the
    strongest penalty within one standard error of the minimum CV RMSE.
    Coefficients are fitted on all supplied rows solely for path description;
    use held-out validation/test rows for model assessment.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("X and y pandas indices must match in the same order")
    try:
        values = X.to_numpy(dtype=float)
        target = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X and y must be numeric") from exc
    if (target.ndim != 1 or len(target) != len(X) or
            not np.isfinite(values).all() or not np.isfinite(target).all()):
        raise ValueError("X and y must have matching finite numeric rows")
    if model not in ("ridge", "lasso", "elasticnet"):
        raise ValueError("model must be ridge, lasso, or elasticnet")
    if alphas is None:
        alphas = np.logspace(-3, 2, 16)
    try:
        grid = np.asarray(alphas, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("alphas must be positive finite numbers") from exc
    if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or (grid <= 0).any() or len(np.unique(grid)) != len(grid):
        raise ValueError("alphas must contain at least two distinct positive finite values")
    grid = np.sort(grid)
    builders = {"ridge": make_ridge_regressor,
                "lasso": make_lasso_regressor,
                "elasticnet": lambda alpha, scale: make_elasticnet_regressor(
                    alpha=alpha, l1_ratio=l1_ratio, scale=scale)}
    folds = _regression_folds(X, y, cv, None, random_state)
    rows, coefficient_rows = [], []
    for alpha in grid:
        pipeline = builders[model](alpha=float(alpha), scale=scale)
        fold_scores = cross_validate(
            pipeline, X, y, cv=folds, scoring="neg_root_mean_squared_error",
            return_train_score=True, error_score="raise")
        train_errors = -fold_scores["train_score"]
        validation_errors = -fold_scores["test_score"]
        fitted = pipeline.fit(X, y)
        weights = fitted.named_steps["model"].coef_
        rows.append({"alpha": float(alpha),
                     "train_mean": float(train_errors.mean()),
                     "validation_mean": float(validation_errors.mean()),
                     "validation_std": float(validation_errors.std(ddof=1)),
                     "validation_se": float(validation_errors.std(ddof=1) / np.sqrt(len(folds))),
                     "n_nonzero": int(np.count_nonzero(np.abs(weights) > 1e-8))})
        coefficient_rows.append({"alpha": float(alpha),
                                 **dict(zip(X.columns, np.asarray(weights, dtype=float)))})
    scores = pd.DataFrame(rows)
    coefficients = pd.DataFrame(coefficient_rows)
    best = scores.loc[scores.validation_mean.idxmin()]
    eligible = scores[scores.validation_mean <= best.validation_mean + best.validation_se]
    return RegularizationPathResult(scores, coefficients, float(best.alpha),
                                    float(eligible.alpha.max()), model)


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
