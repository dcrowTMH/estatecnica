"""Statistical testing helpers for categorical analysis."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import Table2x2, cochrans_q, mcnemar
from statsmodels.stats.proportion import (confint_proportions_2indep,
                                          proportions_ztest)

from estatecnica.core import (CategoricalTestResult, StatTestResult,
                              validate_alpha, validate_alternative)


def _counts(successes, n, name):
    if (not isinstance(successes, int) or isinstance(successes, bool) or
            not isinstance(n, int) or isinstance(n, bool) or
            n < 1 or not 0 <= successes <= n):
        raise ValueError(f"{name} needs integer successes between 0 and n")


def one_sample_proportion_test(successes, n_obs, p0=0.5, alpha=0.05,
                               alternative="two-sided", method="exact") -> StatTestResult:
    """Exact binomial or asymptotic z test with a Wilson proportion interval."""
    _counts(successes, n_obs, "sample")
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if not np.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("p0 must be between 0 and 1")
    if method not in ("exact", "ztest"):
        raise ValueError("method must be 'exact' or 'ztest'")
    exact = stats.binomtest(successes, n_obs, p0, alternative=alternative)
    interval = exact.proportion_ci(confidence_level=1 - alpha, method="wilson")
    if method == "exact":
        statistic, pvalue = float(successes), float(exact.pvalue)
    else:
        if p0 in (0, 1):
            raise ValueError("z test needs 0 < p0 < 1; use exact at the boundary")
        statistic = (successes / n_obs - p0) / np.sqrt(p0 * (1 - p0) / n_obs)
        pvalue = (2 * stats.norm.sf(abs(statistic)) if alternative == "two-sided" else
                  stats.norm.sf(statistic) if alternative == "greater" else
                  stats.norm.cdf(statistic))
    return StatTestResult("exact_binomial" if method == "exact" else "one_proportion_z",
                          "parametric",
                          statistic, pvalue, bool(pvalue < alpha), alpha,
                          alternative, successes / n_obs, "proportion",
                          float(interval.low), float(interval.high), 1 - alpha, (n_obs,),
                          ci_estimand="proportion", ci_method="wilson_score")


def two_sample_proportion_test(success_a, n_a, success_b, n_b,
                               alpha=0.05) -> StatTestResult:
    """Compare proportions with a z test and Newcombe difference interval."""
    _counts(success_a, n_a, "group A")
    _counts(success_b, n_b, "group B")
    alpha = validate_alpha(alpha)
    if success_a + success_b in (0, n_a + n_b):
        raise ValueError("two-proportion z test needs nonzero pooled variation; consider an exact test")
    statistic, pvalue = proportions_ztest([success_a, success_b], [n_a, n_b])
    if not np.isfinite(statistic) or not np.isfinite(pvalue):
        raise ValueError("two-proportion z test is undefined for these counts")
    lower, upper = confint_proportions_2indep(success_a, n_a, success_b, n_b,
                                               method="newcomb", compare="diff", alpha=alpha)
    return StatTestResult("two_proportion_z", "parametric", float(statistic),
                          float(pvalue), bool(pvalue < alpha), alpha, "two-sided",
                          success_a / n_a - success_b / n_b, "proportion_difference",
                          float(lower), float(upper), 1 - alpha, (n_a, n_b),
                          ci_estimand="proportion_difference", ci_method="newcombe")


def chi_square_independence_test(table, alpha=0.05,
                                 correction=True) -> CategoricalTestResult:
    """Test independence and return expected counts and Pearson residuals."""
    frame = pd.DataFrame(table)
    values = frame.to_numpy(dtype=float)
    if (values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all()
            or (values < 0).any() or values.sum() == 0):
        raise ValueError("table needs a nonnegative, nonempty 2D count grid")
    if not np.all(values == np.floor(values)):
        raise ValueError("table counts must be integers")
    if (values.sum(axis=0) == 0).any() or (values.sum(axis=1) == 0).any():
        raise ValueError("table rows and columns must have positive totals")
    alpha = validate_alpha(alpha)
    statistic, pvalue, _, expected = stats.chi2_contingency(values, correction=correction)
    n = values.sum()
    row_fraction = values.sum(axis=1, keepdims=True) / n
    column_fraction = values.sum(axis=0, keepdims=True) / n
    residuals = ((values - expected) /
                 np.sqrt(expected * (1 - row_fraction) * (1 - column_fraction)))
    warning = ("some expected counts are below 5",) if (expected < 5).any() else ()
    test = StatTestResult("chi_square_independence", "nonparametric", float(statistic),
                          float(pvalue), bool(pvalue < alpha), alpha, "two-sided",
                          warnings=warning, sample_sizes=(int(n),))
    return CategoricalTestResult(
        test, pd.DataFrame(expected, index=frame.index, columns=frame.columns),
        pd.DataFrame(residuals, index=frame.index, columns=frame.columns),
        float(np.sqrt(statistic / (n * (min(values.shape) - 1)))),
        float(np.sqrt(statistic / n)) if values.shape == (2, 2) else None,
    )


def fisher_exact_test(table_2x2, alpha=0.05,
                      alternative="two-sided") -> StatTestResult:
    """Exact 2x2 test with odds ratio and conditional interval."""
    values = np.asarray(table_2x2)
    if values.shape != (2, 2) or not np.issubdtype(values.dtype, np.integer) or (values < 0).any():
        raise ValueError("table_2x2 must contain nonnegative integer counts")
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    test = stats.fisher_exact(values, alternative=alternative)
    if not np.isfinite(test.pvalue):
        raise ValueError("Fisher exact test is undefined for these counts")
    odds = stats.contingency.odds_ratio(values, kind="conditional")
    interval = odds.confidence_interval(1 - alpha, alternative=alternative)
    return StatTestResult("fisher_exact", "nonparametric", float(test.statistic),
                          float(test.pvalue), bool(test.pvalue < alpha), alpha,
                          alternative, float(odds.statistic), "odds_ratio",
                          float(interval.low), float(interval.high), 1 - alpha,
                          (int(values[0].sum()), int(values[1].sum())),
                          ci_estimand="conditional_odds_ratio",
                          ci_method="conditional_exact")


def mcnemar_test(table_2x2, exact=True, correction=True,
                 alpha=0.05) -> StatTestResult:
    """Test discordant counts in paired binary observations."""
    values = np.asarray(table_2x2)
    if values.shape != (2, 2) or not np.issubdtype(values.dtype, np.integer) or (values < 0).any():
        raise ValueError("table_2x2 must contain nonnegative integer counts")
    alpha = validate_alpha(alpha)
    if values[0, 1] + values[1, 0] == 0:
        raise ValueError("McNemar test needs at least one discordant pair")
    test = mcnemar(values, exact=exact, correction=correction)
    return StatTestResult("mcnemar", "nonparametric", float(test.statistic),
                          float(test.pvalue), bool(test.pvalue < alpha), alpha,
                          "two-sided", sample_sizes=(int(values.sum()),),
                          details={"exact": exact, "discordant_pairs": int(values[0, 1] + values[1, 0])})


def chi_square_goodness_of_fit(observed, expected=None, alpha=0.05) -> StatTestResult:
    """Compare category counts with prespecified expected counts or uniformity."""
    counts = np.asarray(observed, dtype=float)
    if (counts.ndim != 1 or len(counts) < 2 or not np.isfinite(counts).all()
            or (counts < 0).any() or counts.sum() == 0 or
            not np.all(counts == np.floor(counts))):
        raise ValueError("observed needs at least two nonnegative integer counts")
    alpha = validate_alpha(alpha)
    target = np.full(len(counts), counts.mean()) if expected is None else np.asarray(expected, dtype=float)
    if (target.shape != counts.shape or not np.isfinite(target).all() or
            (target <= 0).any() or not np.isclose(target.sum(), counts.sum())):
        raise ValueError("expected counts must be positive and sum to observed total")
    test = stats.chisquare(counts, target)
    warning = ("some expected counts are below 5",) if (target < 5).any() else ()
    return StatTestResult("chi_square_gof", "nonparametric", float(test.statistic),
                          float(test.pvalue), bool(test.pvalue < alpha), alpha,
                          "two-sided", sample_sizes=(int(counts.sum()),), warnings=warning,
                          details={"expected": target.tolist()})


def cochrans_q_test(binary_matrix, alpha=0.05) -> StatTestResult:
    """Compare three or more paired binary treatments or conditions."""
    values = np.asarray(binary_matrix)
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 3 or
            not np.isin(values, [0, 1]).all()):
        raise ValueError("binary_matrix needs paired rows and at least three 0/1 columns")
    alpha = validate_alpha(alpha)
    test = cochrans_q(values)
    if not np.isfinite(test.statistic) or not np.isfinite(test.pvalue):
        raise ValueError("Cochran's Q is undefined without discordant treatment outcomes")
    return StatTestResult("cochrans_q", "nonparametric", float(test.statistic),
                          float(test.pvalue), bool(test.pvalue < alpha), alpha,
                          "two-sided", sample_sizes=(values.shape[0], values.shape[1]))


def odds_ratio_and_risk_ratio(table_2x2, alpha=0.05):
    """Return 2x2 odds and risk ratios with confidence intervals."""
    values = np.asarray(table_2x2)
    if (values.shape != (2, 2) or not np.issubdtype(values.dtype, np.integer)
            or (values <= 0).any()):
        raise ValueError("table_2x2 must contain positive integer counts for finite ratios")
    alpha = validate_alpha(alpha)
    table = Table2x2(values, shift_zeros=False)
    or_lower, or_upper = table.oddsratio_confint(alpha=alpha)
    rr_lower, rr_upper = table.riskratio_confint(alpha=alpha)
    return {"odds_ratio": float(table.oddsratio),
            "odds_ratio_ci": (float(or_lower), float(or_upper)),
            "risk_ratio": float(table.riskratio),
            "risk_ratio_ci": (float(rr_lower), float(rr_upper))}


def _simulation_inputs(n_samples, n_simulations, alpha, seed):
    if (not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1 or
            not isinstance(n_simulations, int) or isinstance(n_simulations, bool) or n_simulations < 1):
        raise ValueError("n_samples and n_simulations must be positive integers")
    return validate_alpha(alpha), np.random.default_rng(seed)


def _probabilities(probabilities, min_size=2):
    values = np.asarray(probabilities, dtype=float)
    if (values.ndim != 1 or len(values) < min_size or not np.isfinite(values).all() or
            (values < 0).any() or not np.isclose(values.sum(), 1)):
        raise ValueError("probabilities must be a nonnegative vector summing to one")
    return values


def simulate_proportion_test(n_samples=30, p0=0.5, true_p=0.5,
                             n_simulations=1000, alpha=0.05,
                             seed=None) -> pd.DataFrame:
    """Simulate exact one-sample binomial tests under a chosen true proportion."""
    alpha, rng = _simulation_inputs(n_samples, n_simulations, alpha, seed)
    if not np.isfinite([p0, true_p]).all() or not 0 <= p0 <= 1 or not 0 <= true_p <= 1:
        raise ValueError("p0 and true_p must be proportions in [0,1]")
    successes = rng.binomial(n_samples, true_p, size=n_simulations)
    pvalue = np.array([stats.binomtest(int(count), n_samples, p0).pvalue
                       for count in successes])
    return pd.DataFrame({"Successes": successes, "P-Value": pvalue,
                         "Reject Null": pvalue < alpha})


def simulate_two_sample_proportion_test(n_a=30, n_b=30, true_p_a=0.5,
                                        true_p_b=0.5, n_simulations=1000,
                                        alpha=0.05, seed=None) -> pd.DataFrame:
    """Simulate two-proportion z tests and flag draws with undefined variance."""
    alpha, rng = _simulation_inputs(n_a, n_simulations, alpha, seed)
    _simulation_inputs(n_b, n_simulations, alpha, seed)
    if (not np.isfinite([true_p_a, true_p_b]).all() or
            not 0 <= true_p_a <= 1 or not 0 <= true_p_b <= 1):
        raise ValueError("true proportions must be in [0,1]")
    successes_a = rng.binomial(n_a, true_p_a, size=n_simulations)
    successes_b = rng.binomial(n_b, true_p_b, size=n_simulations)
    pooled = (successes_a + successes_b) / (n_a + n_b)
    standard_error = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    statistic = np.divide(successes_a / n_a - successes_b / n_b, standard_error,
                          out=np.full(n_simulations, np.nan), where=standard_error > 0)
    pvalue = 2 * stats.norm.sf(np.abs(statistic))
    valid = np.isfinite(pvalue)
    return pd.DataFrame({"Successes A": successes_a, "Successes B": successes_b,
                         "Z-Statistic": statistic, "P-Value": pvalue,
                         "Valid Test": valid, "Reject Null": pvalue < alpha})


def simulate_chi_square_gof(n_samples=100, expected_probabilities=(0.5, 0.5),
                            true_probabilities=None, n_simulations=1000,
                            alpha=0.05, seed=None) -> pd.DataFrame:
    """Simulate goodness-of-fit tests from specified categorical probabilities."""
    alpha, rng = _simulation_inputs(n_samples, n_simulations, alpha, seed)
    expected = _probabilities(expected_probabilities)
    observed = expected if true_probabilities is None else _probabilities(true_probabilities)
    if len(expected) != len(observed) or (expected == 0).any():
        raise ValueError("expected probabilities must be positive and match true probabilities")
    draws = rng.multinomial(n_samples, observed, size=n_simulations)
    statistic, pvalue = stats.chisquare(draws, n_samples * expected, axis=1)
    return pd.DataFrame({"Chi-Square": statistic, "P-Value": pvalue,
                         "Reject Null": pvalue < alpha})


def simulate_chi_square_independence(n_samples=100, joint_probabilities=None,
                                     n_simulations=1000, alpha=0.05,
                                     seed=None) -> pd.DataFrame:
    """Simulate independence tests from a 2D joint probability grid."""
    alpha, rng = _simulation_inputs(n_samples, n_simulations, alpha, seed)
    probabilities = (np.full((2, 2), 0.25) if joint_probabilities is None else
                     np.asarray(joint_probabilities, dtype=float))
    if (probabilities.ndim != 2 or min(probabilities.shape) < 2 or
            not np.isfinite(probabilities).all() or (probabilities < 0).any() or
            not np.isclose(probabilities.sum(), 1)):
        raise ValueError("joint_probabilities must be a 2D nonnegative grid summing to one")
    draws = rng.multinomial(n_samples, probabilities.ravel(), size=n_simulations)
    statistics, pvalues = [], []
    for draw in draws:
        table = draw.reshape(probabilities.shape)
        if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
            statistics.append(np.nan)
            pvalues.append(np.nan)
        else:
            statistic, pvalue, _, _ = stats.chi2_contingency(table, correction=False)
            statistics.append(statistic)
            pvalues.append(pvalue)
    pvalues = np.asarray(pvalues)
    return pd.DataFrame({"Chi-Square": statistics, "P-Value": pvalues,
                         "Valid Test": np.isfinite(pvalues),
                         "Reject Null": pvalues < alpha})
