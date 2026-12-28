"""Joint Wald inference for multiply imputed OLS coefficients."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import f

from .multicategorical_imputation import PooledMultiCategoricalOlsResult
from .multiple_imputation import PooledCategoricalOlsResult, PooledOlsResult


@dataclass(frozen=True)
class PooledWaldResult:
    """D1 pooled multiparameter Wald test against zero coefficients."""

    terms: tuple
    f_statistic: float
    df_num: int
    df_denom: float
    p_value: float
    relative_increase_variance: float
    method: str = "D1"


def pooled_ols_wald_test(pooled: PooledOlsResult, terms) -> PooledWaldResult:
    """Test a joint zero restriction using D1 pooled within/between covariance.

    Uses the large-sample D1 F approximation; this is not the individual-term
    Barnard-Rubin test. Terms must have the same meaning and order in every
    imputation, as enforced by the pooled OLS builders.
    """
    if not isinstance(pooled, PooledOlsResult):
        raise ValueError("pooled must be a PooledOlsResult")
    if isinstance(terms, (str, bytes)):
        raise ValueError("terms must be a nonempty sequence of distinct coefficient names")
    try:
        selected = tuple(terms)
    except TypeError as exc:
        raise ValueError("terms must be a nonempty sequence of coefficient names") from exc
    if (not selected or len(set(selected)) != len(selected) or
            not set(selected).issubset(pooled.coefficients.index)):
        raise ValueError("terms must be distinct coefficients in pooled result")
    m = pooled.n_imputations
    k = len(selected)
    if len(pooled.per_imputation_covariance) != m or m < 2:
        raise ValueError("pooled result needs one full covariance matrix per imputation")
    try:
        estimates = pooled.per_imputation.pivot(
            index="imputation", columns="term", values="estimate").loc[
                list(range(1, m + 1)), list(selected)].to_numpy(dtype=float)
    except (KeyError, ValueError) as exc:
        raise ValueError("per-imputation estimates are missing selected terms") from exc
    if not np.isfinite(estimates).all():
        raise ValueError("per-imputation estimates must be finite")
    matrices = []
    for covariance in pooled.per_imputation_covariance:
        if (not isinstance(covariance, pd.DataFrame) or
                not set(selected).issubset(covariance.index) or
                not set(selected).issubset(covariance.columns)):
            raise ValueError("each covariance matrix must contain the selected terms")
        matrix = covariance.loc[list(selected), list(selected)].to_numpy(dtype=float)
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
            raise ValueError("covariance matrices must be finite and symmetric")
        matrices.append(matrix)
    within = np.mean(matrices, axis=0)
    if np.linalg.eigvalsh(within).min() <= 0:
        raise ValueError("pooled within covariance must be positive definite")
    between = np.atleast_2d(np.cov(estimates, rowvar=False, ddof=1))
    relative_increase = float((1 + 1/m) * np.trace(
        np.linalg.solve(within, between)) / k)
    relative_increase = (0.0 if abs(relative_increase) < 1e-12
                         else max(0.0, relative_increase))
    average = estimates.mean(axis=0)
    statistic = float(average @ np.linalg.solve(
        (1 + relative_increase) * within, average) / k)
    t = k * (m - 1)
    if relative_increase == 0:
        df_denom = float("inf")
    elif t > 4:
        df_denom = 4 + (t - 4) * (1 + (1 - 2/t) / relative_increase)**2
    else:
        df_denom = t * (1 + 1/k) * (1 + 1/relative_increase)**2 / 2
    return PooledWaldResult(
        terms=selected, f_statistic=statistic, df_num=k,
        df_denom=float(df_denom), p_value=float(f.sf(statistic, k, df_denom)),
        relative_increase_variance=relative_increase)


def test_pooled_categorical_factor(pooled: PooledOlsResult,
                                   column: str) -> PooledWaldResult:
    """Jointly test every nonreference dummy for a pooled OLS factor."""
    if isinstance(pooled, PooledMultiCategoricalOlsResult):
        if column not in pooled.categorical_columns:
            raise ValueError("column must be an imputed categorical factor")
        levels = pooled.levels[column]
    elif isinstance(pooled, PooledCategoricalOlsResult):
        if column != pooled.categorical_column:
            raise ValueError("column must be the imputed categorical factor")
        levels = pooled.levels
    else:
        raise ValueError("pooled must be a categorical pooled OLS result")
    return pooled_ols_wald_test(
        pooled, [f"{column}[{level}]" for level in levels[1:]])
