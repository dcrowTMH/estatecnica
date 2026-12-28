"""Chained OLS imputation with several incomplete categorical predictors."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

from .multiple_imputation import (PooledOlsResult, _fit_multinomial_imputer,
                                  _pool_ols_coefficients, _sample_multinomial_codes)
from .regression import fit_ols_summary


@dataclass(frozen=True)
class PooledMultiCategoricalOlsResult(PooledOlsResult):
    """Pooled inference and per-chain audits for multiple categorical columns."""

    categorical_columns: tuple
    levels: dict
    references: dict
    imputed_counts: pd.DataFrame
    numeric_imputed_means: pd.DataFrame
    chain_trace: pd.DataFrame
    n_cycles: int


def _validate_inputs(X, y, categorical_columns, references,
                     n_imputations, n_cycles, random_state, alpha):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if not isinstance(y, pd.Series) or not X.index.equals(y.index):
        raise ValueError("y must be a complete Series aligned with X")
    if (isinstance(categorical_columns, (str, bytes)) or
            not isinstance(categorical_columns, (list, tuple)) or
            len(categorical_columns) < 2 or
            any(not isinstance(name, str) or name not in X.columns
                for name in categorical_columns) or
            len(set(categorical_columns)) != len(categorical_columns)):
        raise ValueError("categorical_columns must name at least two distinct columns in X")
    if references is not None and (not isinstance(references, Mapping) or
                                   set(references) - set(categorical_columns)):
        raise ValueError("references must map categorical columns to observed levels")
    if (not isinstance(n_imputations, int) or isinstance(n_imputations, bool)
            or n_imputations < 2):
        raise ValueError("n_imputations must be an integer of at least 2")
    if not isinstance(n_cycles, int) or isinstance(n_cycles, bool) or n_cycles < 2:
        raise ValueError("n_cycles must be an integer of at least 2")
    if (not isinstance(random_state, int) or isinstance(random_state, bool)
            or random_state < 0):
        raise ValueError("random_state must be a nonnegative integer")
    if (not isinstance(alpha, (int, float, np.number)) or isinstance(alpha, bool)
            or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    columns = tuple(categorical_columns)
    chosen = {} if references is None else dict(references)
    levels, missing, codes = {}, {}, {}
    for name in columns:
        series = X[name]
        missing[name] = series.isna().to_numpy()
        if not missing[name].any():
            raise ValueError(f"categorical column {name!r} must have missing values")
        try:
            observed_levels = tuple(sorted(pd.unique(series.loc[~missing[name]])))
        except TypeError as exc:
            raise ValueError(f"categorical levels in {name!r} must be orderable") from exc
        if len(observed_levels) < 2:
            raise ValueError(f"categorical column {name!r} needs two observed levels")
        reference = chosen.get(name, observed_levels[0])
        if reference not in observed_levels:
            raise ValueError(f"reference for {name!r} must be an observed level")
        chosen[name] = reference
        levels[name] = (reference,) + tuple(level for level in observed_levels
                                             if level != reference)
        codes[name] = pd.Categorical(series, categories=levels[name]).codes
    numeric_columns = [name for name in X.columns if name not in columns]
    try:
        numeric = X[numeric_columns].to_numpy(dtype=float)
        target = y.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("other predictors and y must be numeric") from exc
    numeric_missing = np.isnan(numeric)
    if (np.isinf(numeric).any() or np.isnan(numeric).all(axis=0).any()
            or not np.isfinite(target).all()):
        raise ValueError("numeric predictors need observed finite values and y must be complete")
    term_names = numeric_columns + [f"{name}[{level}]" for name in columns
                                    for level in levels[name][1:]]
    if len(set(term_names + ["const"])) != len(term_names) + 1:
        raise ValueError("numeric and categorical coefficient names must be unique")
    n_parameters = 1 + len(term_names)
    if len(y) <= n_parameters:
        raise ValueError("need more rows than OLS parameters")
    return (columns, numeric_columns, numeric, numeric_missing, target,
            levels, chosen, missing, codes, term_names, n_parameters)


def pool_multicategorical_imputation_ols(
        X: pd.DataFrame, y: pd.Series, categorical_columns,
        references=None, n_imputations=20, n_cycles=5,
        random_state=42, alpha=0.05) -> PooledMultiCategoricalOlsResult:
    """Pool OLS after chained imputation of several categorical predictors.

    Numeric predictors may be complete or incomplete; the outcome must be
    complete. Each categorical column uses its own multinomial-logit model
    conditioned on current values of the other predictors and the outcome.
    This approximate fully conditional workflow requires plausible models,
    enough observed category cases, and visual review of chain traces.
    """
    (columns, numeric_columns, numeric, numeric_missing, target, levels,
     references, missing, codes, term_names, n_parameters) = _validate_inputs(
         X, y, categorical_columns, references, n_imputations, n_cycles,
         random_state, alpha)
    seeds = np.random.SeedSequence(random_state).spawn(n_imputations)
    estimates, variances, rows, covariances = [], [], [], []
    count_rows, mean_rows, trace_rows = [], [], []
    terms = None
    numeric_y = pd.Series(target, index=y.index)

    def dummies(completed_codes, except_column=None):
        return [(completed_codes[name][:, None] ==
                 np.arange(1, len(levels[name]))).astype(float)
                for name in columns if name != except_column]

    def record_trace(chain, cycle, completed_numeric, completed_codes):
        for index, name in enumerate(numeric_columns):
            values = completed_numeric[numeric_missing[:, index], index]
            if len(values):
                for statistic, value in (("mean", values.mean()),
                                         ("std", values.std(ddof=0))):
                    trace_rows.append({"imputation": chain, "cycle": cycle,
                                       "variable": name, "statistic": statistic,
                                       "value": float(value),
                                       "missing_count": len(values)})
        for name in columns:
            imputed = completed_codes[name][missing[name]]
            for index, level in enumerate(levels[name]):
                trace_rows.append({"imputation": chain, "cycle": cycle,
                                   "variable": f"{name}[{level}]",
                                   "statistic": "proportion",
                                   "value": float(np.mean(imputed == index)),
                                   "missing_count": len(imputed)})

    for number, seed in enumerate(seeds, start=1):
        rng = np.random.default_rng(seed)
        completed_numeric = numeric.copy()
        for index in range(len(numeric_columns)):
            mask = numeric_missing[:, index]
            if mask.any():
                completed_numeric[mask, index] = rng.choice(
                    numeric[~mask, index], size=mask.sum(), replace=True)
        completed_codes = {name: original.copy() for name, original in codes.items()}
        for name in columns:
            completed_codes[name][missing[name]] = rng.choice(
                codes[name][~missing[name]], size=missing[name].sum(), replace=True)
        record_trace(number, 0, completed_numeric, completed_codes)

        for cycle in range(1, n_cycles + 1):
            for index, name in enumerate(numeric_columns):
                mask = numeric_missing[:, index]
                if not mask.any():
                    continue
                others = [j for j in range(len(numeric_columns)) if j != index]
                conditions = np.column_stack([completed_numeric[:, others],
                                               *dummies(completed_codes), target])
                scaler = StandardScaler().fit(conditions[~mask])
                model = BayesianRidge().fit(scaler.transform(conditions[~mask]),
                                            numeric[~mask, index])
                mean, std = model.predict(scaler.transform(conditions[mask]),
                                          return_std=True)
                if not np.isfinite(mean).all() or not np.isfinite(std).all():
                    raise ValueError(f"numeric imputation for {name!r} is nonfinite")
                completed_numeric[mask, index] = rng.normal(mean, std)
            for name in columns:
                conditions = np.column_stack([completed_numeric,
                                               *dummies(completed_codes, name), target])
                predictors = sm.add_constant(StandardScaler().fit_transform(conditions),
                                             has_constant="add")
                try:
                    parameters, covariance = _fit_multinomial_imputer(
                        codes[name], predictors, ~missing[name])
                except ValueError as exc:
                    raise ValueError(f"imputation model for {name!r} failed: {exc}") from exc
                completed_codes[name][missing[name]] = _sample_multinomial_codes(
                    parameters, covariance, predictors[missing[name]], rng)
            record_trace(number, cycle, completed_numeric, completed_codes)

        if not np.isfinite(completed_numeric).all():
            raise ValueError("numeric imputation produced nonfinite draws")
        for name in columns:
            for index, level in enumerate(levels[name]):
                count_rows.append({"imputation": number, "column": name,
                                   "level": level, "imputed_count": int(np.count_nonzero(
                                       completed_codes[name][missing[name]] == index))})
        for index, name in enumerate(numeric_columns):
            mask = numeric_missing[:, index]
            if mask.any():
                mean_rows.append({"imputation": number, "column": name,
                                  "imputed_mean": float(completed_numeric[mask, index].mean())})
        design = pd.DataFrame(completed_numeric, index=X.index, columns=numeric_columns)
        for name in columns:
            for index, level in enumerate(levels[name][1:], start=1):
                design[f"{name}[{level}]"] = (completed_codes[name] == index).astype(float)
        try:
            fit = fit_ols_summary(design, numeric_y, compute_vif=False)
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
                                    len(y) - n_parameters, alpha)
    return PooledMultiCategoricalOlsResult(
        coefficients=pooled, per_imputation=pd.DataFrame(rows),
        n_imputations=n_imputations, n_observations=len(y),
        missing_counts=X.isna().sum().rename("missing_count"),
        per_imputation_covariance=tuple(covariances),
        categorical_columns=columns, levels=levels, references=references,
        imputed_counts=pd.DataFrame(count_rows),
        numeric_imputed_means=pd.DataFrame(
            mean_rows, columns=["imputation", "column", "imputed_mean"]),
        chain_trace=pd.DataFrame(trace_rows), n_cycles=n_cycles)
