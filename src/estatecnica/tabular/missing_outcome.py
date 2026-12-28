"""Numeric OLS inference with an explicitly chosen missing-outcome policy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .missing import make_iterative_imputer
from .multiple_imputation import PooledOlsResult, _pool_ols_coefficients
from .regression import fit_ols_summary


@dataclass(frozen=True)
class PooledOutcomeOlsResult(PooledOlsResult):
    """Pooled OLS inference and audit for an incomplete continuous outcome."""

    analysis: str
    n_missing_outcome: int
    n_analyzed: int
    auxiliary_columns: tuple
    imputed_outcome_summary: pd.DataFrame


@dataclass(frozen=True)
class OutcomeSensitivityResult:
    """Pooled OLS inference across shifts to imputed continuous outcomes."""

    coefficients: pd.DataFrame
    per_imputation: pd.DataFrame
    deltas: tuple
    n_imputations: int
    n_observations: int
    n_missing_outcome: int
    auxiliary_columns: tuple
    missing_counts: pd.Series


def _prepare_outcome_inputs(X, y, analysis, auxiliary, n_imputations,
                            max_iter, random_state, add_intercept, alpha):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if not isinstance(y, pd.Series) or not X.index.equals(y.index):
        raise ValueError("y must be a Series aligned with X")
    if analysis not in ("include_imputed", "observed_only"):
        raise ValueError("analysis must be 'include_imputed' or 'observed_only'")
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
    try:
        predictors = X.to_numpy(dtype=float)
        target = y.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X and y must be numeric") from exc
    if (np.isinf(predictors).any() or np.isnan(predictors).all(axis=0).any()
            or np.isinf(target).any()):
        raise ValueError("observed X and y values must be finite, with no all-missing X column")
    observed_y = np.isfinite(target)
    if observed_y.all():
        raise ValueError("y must contain at least one missing outcome")
    n_parameters = X.shape[1] + int(add_intercept)
    if observed_y.sum() <= n_parameters:
        raise ValueError("need more observed outcomes than OLS parameters")
    if auxiliary is None:
        aux_values = np.empty((len(X), 0))
        aux_columns = ()
    else:
        if (not isinstance(auxiliary, pd.DataFrame) or
                not auxiliary.index.equals(X.index) or
                not auxiliary.columns.is_unique or
                set(auxiliary.columns) & set(X.columns)):
            raise ValueError("auxiliary must have aligned rows, unique columns, and no X names")
        try:
            aux_values = auxiliary.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("auxiliary must be complete and numeric") from exc
        if not np.isfinite(aux_values).all():
            raise ValueError("auxiliary must be complete and finite")
        aux_columns = tuple(auxiliary.columns)

    target_name = "__imputation_outcome__"
    joint = pd.DataFrame(predictors, index=X.index,
                         columns=[f"__predictor_{i}__" for i in range(X.shape[1])])
    for index in range(aux_values.shape[1]):
        joint[f"__auxiliary_{index}__"] = aux_values[:, index]
    joint[target_name] = target
    return joint, predictors, target, observed_y, aux_values, aux_columns, n_parameters


def _completed_outcome_draws(joint, predictors, target, observed_y, aux_values,
                             n_imputations, max_iter, random_state):
    """Yield completed numeric X and y with all originally observed cells fixed."""
    seeds = np.random.SeedSequence(random_state).spawn(n_imputations)
    for number, seed in enumerate(seeds, start=1):
        imputer = make_iterative_imputer(
            sample_posterior=True, max_iter=max_iter,
            random_state=int(seed.generate_state(1)[0]))
        completed = imputer.fit_transform(joint)
        array = completed.to_numpy(dtype=float)
        completed_X = array[:, :predictors.shape[1]]
        completed_y = array[:, -1]
        if (not np.isfinite(array).all() or
                not np.allclose(completed_X[~np.isnan(predictors)],
                                predictors[~np.isnan(predictors)]) or
                not np.allclose(completed_y[observed_y], target[observed_y]) or
                not np.allclose(array[:, predictors.shape[1]:-1], aux_values)):
            raise ValueError("imputation did not preserve observed inputs")
        yield number, completed_X, completed_y


def pool_missing_outcome_ols(
        X: pd.DataFrame, y: pd.Series, *, analysis: str,
        auxiliary: pd.DataFrame = None, n_imputations=20, max_iter=10,
        random_state=42, add_intercept=True, alpha=0.05) -> PooledOutcomeOlsResult:
    """Pool OLS after joint stochastic imputation of numeric X and missing y.

    ``analysis='include_imputed'`` fits each completed dataset on all rows.
    ``analysis='observed_only'`` uses imputed outcomes to help complete X but
    excludes originally missing-outcome rows from each final OLS fit (MID).
    Complete numeric auxiliary columns enter imputation only. Their value for
    outcome inference depends on the missingness assumptions and the analysis
    policy. This is an inference workflow, not a predictive CV pipeline.
    """
    (joint, predictors, target, observed_y, aux_values, aux_columns,
     n_parameters) = _prepare_outcome_inputs(
         X, y, analysis, auxiliary, n_imputations, max_iter,
         random_state, add_intercept, alpha)
    analyzed = np.ones(len(y), dtype=bool) if analysis == "include_imputed" else observed_y
    n_analyzed = int(analyzed.sum())
    estimates, variances, covariances, rows, outcome_rows = [], [], [], [], []
    terms = None
    for number, completed_X, completed_y in _completed_outcome_draws(
            joint, predictors, target, observed_y, aux_values,
            n_imputations, max_iter, random_state):
        outcome_rows.append({"imputation": number,
                             "imputed_mean": float(completed_y[~observed_y].mean()),
                             "imputed_std": float(completed_y[~observed_y].std(ddof=0))})
        fit_X = pd.DataFrame(completed_X[analyzed], index=X.index[analyzed],
                             columns=X.columns)
        fit_y = pd.Series(completed_y[analyzed], index=y.index[analyzed], name=y.name)
        try:
            fit = fit_ols_summary(fit_X, fit_y, add_intercept=add_intercept,
                                  compute_vif=False)
        except ValueError as exc:
            raise ValueError(f"OLS fit failed in imputation {number}: {exc}") from exc
        coefficients = fit.coefficients
        if terms is None:
            terms = coefficients.index
        estimates.append(coefficients.loc[terms, "estimate"].to_numpy(dtype=float))
        variances.append(coefficients.loc[terms, "std_error"].to_numpy(dtype=float)**2)
        covariances.append(fit.covariance.loc[terms, terms].copy())
        rows.extend({"imputation": number, "term": term,
                     "estimate": float(coefficients.loc[term, "estimate"]),
                     "within_variance": float(coefficients.loc[term, "std_error"]**2)}
                    for term in terms)
    pooled = _pool_ols_coefficients(estimates, variances, terms,
                                    n_analyzed - n_parameters, alpha)
    return PooledOutcomeOlsResult(
        coefficients=pooled, per_imputation=pd.DataFrame(rows),
        n_imputations=n_imputations, n_observations=len(y),
        missing_counts=X.isna().sum().rename("missing_count"),
        per_imputation_covariance=tuple(covariances),
        analysis=analysis, n_missing_outcome=int((~observed_y).sum()),
        n_analyzed=n_analyzed, auxiliary_columns=aux_columns,
        imputed_outcome_summary=pd.DataFrame(outcome_rows))


def sensitivity_missing_outcome_ols(
        X: pd.DataFrame, y: pd.Series, deltas, *,
        auxiliary: pd.DataFrame = None, n_imputations=20, max_iter=10,
        random_state=42, add_intercept=True,
        alpha=0.05) -> OutcomeSensitivityResult:
    """Shift only imputed outcome cells and pool OLS across fixed-delta scenarios.

    Deltas are additive in outcome units. Zero is included as the baseline;
    all scenarios reuse the same completed datasets. This sensitivity check
    analyzes all completed rows, since deleting missing-outcome rows after a
    post-imputation shift would make the shifts irrelevant to the OLS fit.
    Choose plausible deltas before interpreting any tipping point.
    """
    (joint, predictors, target, observed_y, aux_values, aux_columns,
     n_parameters) = _prepare_outcome_inputs(
         X, y, "include_imputed", auxiliary, n_imputations, max_iter,
         random_state, add_intercept, alpha)
    try:
        shifts = np.asarray(deltas, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("deltas must be a one-dimensional sequence of finite numbers") from exc
    if shifts.ndim != 1:
        raise ValueError("deltas must be a one-dimensional sequence")
    if (not shifts.size or not np.isfinite(shifts).all() or
            np.unique(shifts).size != shifts.size):
        raise ValueError("deltas must be a nonempty sequence of unique finite numbers")
    scenarios = tuple(float(value) for value in np.sort(np.unique(np.append(shifts, 0.0))))
    if len(scenarios) == 1:
        raise ValueError("deltas must include at least one nonzero shift")

    estimates = {delta: [] for delta in scenarios}
    variances = {delta: [] for delta in scenarios}
    rows = []
    terms = None
    for number, completed_X, completed_y in _completed_outcome_draws(
            joint, predictors, target, observed_y, aux_values,
            n_imputations, max_iter, random_state):
        fit_X = pd.DataFrame(completed_X, index=X.index, columns=X.columns)
        for delta in scenarios:
            adjusted_y = completed_y.copy()
            adjusted_y[~observed_y] += delta
            if not np.isfinite(adjusted_y).all():
                raise ValueError("delta produced nonfinite outcome values")
            fit_y = pd.Series(adjusted_y, index=y.index, name=y.name)
            try:
                fit = fit_ols_summary(fit_X, fit_y, add_intercept=add_intercept,
                                      compute_vif=False)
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
    return OutcomeSensitivityResult(
        coefficients=pd.concat(pooled_rows, ignore_index=True),
        per_imputation=pd.DataFrame(rows), deltas=scenarios,
        n_imputations=n_imputations, n_observations=len(y),
        n_missing_outcome=int((~observed_y).sum()),
        auxiliary_columns=aux_columns,
        missing_counts=X.isna().sum().rename("missing_count"))
