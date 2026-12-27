"""Multiple-imputation inference for numeric OLS models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t

from .missing import make_iterative_imputer
from .regression import fit_ols_summary


@dataclass(frozen=True)
class PooledOlsResult:
    """Rubin-pooled coefficient inference and its imputation audit trail."""

    coefficients: pd.DataFrame
    per_imputation: pd.DataFrame
    n_imputations: int
    n_observations: int
    missing_counts: pd.Series


@dataclass(frozen=True)
class OlsSensitivityResult:
    """Pooled OLS results across shifts to one incomplete predictor."""

    coefficients: pd.DataFrame
    per_imputation: pd.DataFrame
    shifted_column: str
    deltas: tuple
    n_imputations: int
    n_observations: int
    missing_count: int


def _pool_ols_coefficients(estimates, variances, terms, complete_df, alpha):
    """Apply Rubin variance and Barnard-Rubin small-sample df term by term."""
    q = np.asarray(estimates, dtype=float)
    u = np.asarray(variances, dtype=float)
    if q.shape != u.shape or q.ndim != 2 or q.shape[0] < 2 or q.shape[1] != len(terms):
        raise ValueError("estimates and variances must be matching imputation-by-term arrays")
    if not np.isfinite(q).all() or not np.isfinite(u).all() or (u <= 0).any():
        raise ValueError("imputation estimates need finite positive within variances")
    if complete_df <= 0 or not 0 < alpha < 1:
        raise ValueError("complete_df must be positive and alpha must be in (0, 1)")
    m = q.shape[0]
    average = q.mean(axis=0)
    within = u.mean(axis=0)
    between = q.var(axis=0, ddof=1)
    added = (1 + 1/m) * between
    total = within + added
    missing_fraction = added / total
    old_df = np.divide(m - 1, missing_fraction**2,
                       out=np.full_like(missing_fraction, np.inf),
                       where=missing_fraction > 0)
    observed_df = (1 - missing_fraction) * complete_df * (complete_df + 1) / (complete_df + 3)
    pooled_df = 1 / (1/old_df + 1/observed_df)
    standard_error = np.sqrt(total)
    statistic = average / standard_error
    critical = t.ppf(1 - alpha/2, pooled_df)
    fmi = missing_fraction + (1 - missing_fraction) * 2/(pooled_df + 3)
    return pd.DataFrame({
        "estimate": average,
        "std_error": standard_error,
        "t_stat": statistic,
        "p_value": 2 * t.sf(np.abs(statistic), pooled_df),
        "ci_lower": average - critical * standard_error,
        "ci_upper": average + critical * standard_error,
        "df": pooled_df,
        "within_variance": within,
        "between_variance": between,
        "total_variance": total,
        "fraction_missing_information": fmi,
    }, index=pd.Index(terms, name="term"))


def _validate_ols_imputation_inputs(X, y, n_imputations, max_iter,
                                    random_state, add_intercept, alpha):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if not isinstance(y, pd.Series) or not X.index.equals(y.index):
        raise ValueError("y must be a complete Series aligned with X")
    try:
        values = X.to_numpy(dtype=float)
        target = y.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X and y must be numeric") from exc
    if np.isinf(values).any():
        raise ValueError("observed X values must be finite")
    if not np.isfinite(target).all():
        raise ValueError("y must be complete and finite")
    if not np.isnan(values).any():
        raise ValueError("X must contain at least one missing predictor value")
    if np.isnan(values).all(axis=0).any():
        raise ValueError("each predictor needs at least one observed value")
    if (not isinstance(n_imputations, int) or isinstance(n_imputations, bool)
            or n_imputations < 2):
        raise ValueError("n_imputations must be an integer of at least 2")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if (not isinstance(random_state, int) or isinstance(random_state, bool)
            or random_state < 0):
        raise ValueError("random_state must be a nonnegative integer")
    if (not isinstance(add_intercept, bool) or
            not isinstance(alpha, (int, float, np.number)) or
            isinstance(alpha, bool) or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("add_intercept must be Boolean and alpha must be in (0, 1)")
    n_parameters = X.shape[1] + int(add_intercept)
    if len(y) <= n_parameters:
        raise ValueError("need more rows than OLS parameters")
    return values, target, n_parameters


def _completed_predictors(X, values, target, n_imputations, max_iter,
                          random_state):
    """Yield reproducible completed predictors, leaving observed cells fixed."""
    target_name = "__imputation_target__"
    joint = pd.DataFrame(values, index=X.index,
                         columns=[f"__predictor_{i}__" for i in range(X.shape[1])])
    joint[target_name] = target
    seeds = np.random.SeedSequence(random_state).spawn(n_imputations)
    for seed in seeds:
        imputer = make_iterative_imputer(
            sample_posterior=True, max_iter=max_iter,
            random_state=int(seed.generate_state(1)[0]))
        completed = imputer.fit_transform(joint)
        if (not np.isfinite(completed.to_numpy(dtype=float)).all() or
                not np.allclose(completed[target_name].to_numpy(dtype=float), target)):
            raise ValueError("imputation did not preserve the observed target")
        imputed_X = pd.DataFrame(completed.iloc[:, :X.shape[1]].to_numpy(dtype=float),
                                 index=X.index, columns=X.columns)
        if not np.allclose(imputed_X.to_numpy()[~np.isnan(values)],
                           values[~np.isnan(values)]):
            raise ValueError("imputation changed observed predictor values")
        yield imputed_X


def pool_multiple_imputation_ols(X: pd.DataFrame, y: pd.Series,
                                 n_imputations=20, max_iter=10,
                                 random_state=42, add_intercept=True,
                                 alpha=0.05) -> PooledOlsResult:
    """Pool OLS inference after stochastic imputation of numeric predictors.

    ``y`` must be observed on every row and enters the imputation model as a
    predictor; it is never imputed. Use this for descriptive inference on
    training/analysis rows, not as a predictive validation pipeline. Validity
    still depends on a plausible imputation model and missing-data mechanism.
    """
    values, target, n_parameters = _validate_ols_imputation_inputs(
        X, y, n_imputations, max_iter, random_state, add_intercept, alpha)
    numeric_y = pd.Series(target, index=y.index, name=y.name)
    estimates, variances, rows = [], [], []
    terms = None
    for number, imputed_X in enumerate(_completed_predictors(
            X, values, target, n_imputations, max_iter, random_state), start=1):
        fit = fit_ols_summary(imputed_X, numeric_y, add_intercept=add_intercept,
                              compute_vif=False)
        coefficients = fit.coefficients
        if terms is None:
            terms = coefficients.index
        estimates.append(coefficients.loc[terms, "estimate"].to_numpy(dtype=float))
        variances.append(coefficients.loc[terms, "std_error"].to_numpy(dtype=float)**2)
        rows.extend({"imputation": number, "term": term,
                     "estimate": float(coefficients.loc[term, "estimate"]),
                     "within_variance": float(coefficients.loc[term, "std_error"]**2)}
                    for term in terms)
    pooled = _pool_ols_coefficients(estimates, variances, terms,
                                    len(y) - n_parameters, alpha)
    return PooledOlsResult(
        coefficients=pooled,
        per_imputation=pd.DataFrame(rows),
        n_imputations=n_imputations, n_observations=len(y),
        missing_counts=X.isna().sum().rename("missing_count"),
    )


def sensitivity_multiple_imputation_ols(
        X: pd.DataFrame, y: pd.Series, column: str, deltas,
        n_imputations=20, max_iter=10, random_state=42,
        add_intercept=True, alpha=0.05) -> OlsSensitivityResult:
    """Assess OLS inference after shifting only imputed values of one predictor.

    ``deltas`` are additive shifts in the predictor's original units. Zero is
    included as the unshifted baseline. The same stochastic imputations are
    used in every scenario. This is a user-specified missing-not-at-random
    sensitivity check, not an estimate of the missingness mechanism. Other
    incomplete predictors retain their baseline imputations.
    """
    values, target, n_parameters = _validate_ols_imputation_inputs(
        X, y, n_imputations, max_iter, random_state, add_intercept, alpha)
    if not isinstance(column, str) or column not in X.columns:
        raise ValueError("column must name a predictor in X")
    column_index = X.columns.get_loc(column)
    missing_mask = np.isnan(values[:, column_index])
    if not missing_mask.any():
        raise ValueError("column must have missing values")
    try:
        shifts = np.asarray(deltas, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("deltas must be a one-dimensional sequence of finite numbers") from exc
    if shifts.ndim != 1:
        raise ValueError("deltas must be a one-dimensional sequence")
    if (not shifts.size or not np.isfinite(shifts).all()
            or np.unique(shifts).size != shifts.size):
        raise ValueError("deltas must be a nonempty sequence of unique finite numbers")
    scenarios = tuple(float(value) for value in np.sort(np.unique(np.append(shifts, 0.0))))
    if len(scenarios) == 1:
        raise ValueError("deltas must include at least one nonzero shift")

    numeric_y = pd.Series(target, index=y.index, name=y.name)
    estimates = {delta: [] for delta in scenarios}
    variances = {delta: [] for delta in scenarios}
    rows = []
    terms = None
    for number, completed_X in enumerate(_completed_predictors(
            X, values, target, n_imputations, max_iter, random_state), start=1):
        for delta in scenarios:
            adjusted_X = completed_X.copy()
            adjusted_X.iloc[missing_mask, column_index] += delta
            if not np.isfinite(adjusted_X.to_numpy(dtype=float)).all():
                raise ValueError("delta produced nonfinite predictor values")
            try:
                fit = fit_ols_summary(adjusted_X, numeric_y,
                                      add_intercept=add_intercept, compute_vif=False)
            except ValueError as exc:
                raise ValueError(f"OLS fit failed for delta={delta}: {exc}") from exc
            coefficients = fit.coefficients
            if terms is None:
                terms = coefficients.index
            estimates[delta].append(coefficients.loc[terms, "estimate"].to_numpy(dtype=float))
            variances[delta].append(coefficients.loc[terms, "std_error"].to_numpy(dtype=float)**2)
            rows.extend({"delta": delta, "imputation": number, "term": term,
                         "estimate": float(coefficients.loc[term, "estimate"]),
                         "within_variance": float(coefficients.loc[term, "std_error"]**2)}
                        for term in terms)
    pooled_rows = []
    for delta in scenarios:
        pooled = _pool_ols_coefficients(estimates[delta], variances[delta],
                                        terms, len(y) - n_parameters, alpha)
        pooled.insert(0, "delta", delta)
        pooled_rows.append(pooled.reset_index())
    return OlsSensitivityResult(
        coefficients=pd.concat(pooled_rows, ignore_index=True),
        per_imputation=pd.DataFrame(rows), shifted_column=column,
        deltas=scenarios, n_imputations=n_imputations,
        n_observations=len(y), missing_count=int(missing_mask.sum()))
