"""Statistical tests and simulations for numeric tabular data."""

from typing import Optional
from types import SimpleNamespace
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from estatecnica.core import (BootstrapResult, PostHocResult, StatTestResult, validate_alpha,
                              validate_alternative, validate_groups,
                              validate_numeric_1d, validate_paired_1d)


def simulate_one_sample_ttest(
    sample_size: int = 30,
    population_mean: float = 0,
    sample_mean: float = 2,
    std_dev: float = 3,
    n_simulations: int = 1000,
    alpha: float = 0.05,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Simulate one-sample t-tests on normal samples and return each result.

    Each simulated sample has ``sample_size`` observations drawn with the given
    mean and standard deviation. ``population_mean`` is the null hypothesis.
    The returned columns are ``T-Statistic``, ``P-Value``, and ``Reject Null``.
    Supply ``seed`` for reproducible, independent runs.
    """
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 2:
        raise ValueError("sample_size must be an integer of at least 2")
    if not isinstance(n_simulations, int) or isinstance(n_simulations, bool) or n_simulations < 1:
        raise ValueError("n_simulations must be a positive integer")
    if not np.isfinite(std_dev) or std_dev <= 0:
        raise ValueError("std_dev must be a finite positive number")
    if not np.isfinite(population_mean) or not np.isfinite(sample_mean):
        raise ValueError("population_mean and sample_mean must be finite")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    rng = np.random.default_rng(seed)
    samples = rng.normal(sample_mean, std_dev, size=(n_simulations, sample_size))
    t_statistics, p_values = stats.ttest_1samp(samples, population_mean, axis=1)
    return pd.DataFrame(
        {
            "T-Statistic": t_statistics,
            "P-Value": p_values,
            "Reject Null": p_values < alpha,
        }
    )


def _simulation_count(sample_size, n_simulations):
    if (not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 2 or
            not isinstance(n_simulations, int) or isinstance(n_simulations, bool) or n_simulations < 1):
        raise ValueError("sample_size must be at least 2 and n_simulations positive")


def simulate_one_sample_ztest(sample_size=30, population_mean=0.0,
                              known_std=1.0, sample_mean=0.0, data_std=1.0,
                              n_simulations=1000, alpha=0.05, seed=None) -> pd.DataFrame:
    """Simulate z tests using an externally known null standard deviation."""
    _simulation_count(sample_size, n_simulations)
    alpha = validate_alpha(alpha)
    if (not np.isfinite([population_mean, known_std, sample_mean, data_std]).all() or
            known_std <= 0 or data_std <= 0):
        raise ValueError("means must be finite and standard deviations positive")
    rng = np.random.default_rng(seed)
    samples = rng.normal(sample_mean, data_std, (n_simulations, sample_size))
    statistic = (samples.mean(axis=1) - population_mean) / (known_std / np.sqrt(sample_size))
    pvalue = 2 * stats.norm.sf(np.abs(statistic))
    return pd.DataFrame({"Z-Statistic": statistic, "P-Value": pvalue,
                         "Reject Null": pvalue < alpha})


def simulate_two_sample_ttest(sample_size_a=30, sample_size_b=30,
                              mean_a=0.0, mean_b=0.0, std_a=1.0, std_b=1.0,
                              n_simulations=1000, equal_var=False,
                              alpha=0.05, seed=None) -> pd.DataFrame:
    """Simulate independent two-sample t tests, Welch by default."""
    _simulation_count(sample_size_a, n_simulations)
    _simulation_count(sample_size_b, n_simulations)
    alpha = validate_alpha(alpha)
    if (not np.isfinite([mean_a, mean_b, std_a, std_b]).all() or
            std_a <= 0 or std_b <= 0 or not isinstance(equal_var, bool)):
        raise ValueError("means must be finite, scales positive, and equal_var Boolean")
    rng = np.random.default_rng(seed)
    first = rng.normal(mean_a, std_a, (n_simulations, sample_size_a))
    second = rng.normal(mean_b, std_b, (n_simulations, sample_size_b))
    statistic, pvalue = stats.ttest_ind(first, second, axis=1, equal_var=equal_var)
    return pd.DataFrame({"T-Statistic": statistic, "P-Value": pvalue,
                         "Reject Null": pvalue < alpha})


def simulate_two_sample_ztest(sample_size_a=30, sample_size_b=30,
                              mean_a=0.0, mean_b=0.0, known_std_a=1.0,
                              known_std_b=1.0, n_simulations=1000,
                              alpha=0.05, seed=None) -> pd.DataFrame:
    """Simulate mean-difference z tests when both population scales are known."""
    _simulation_count(sample_size_a, n_simulations)
    _simulation_count(sample_size_b, n_simulations)
    alpha = validate_alpha(alpha)
    if (not np.isfinite([mean_a, mean_b, known_std_a, known_std_b]).all() or
            known_std_a <= 0 or known_std_b <= 0):
        raise ValueError("means must be finite and known scales positive")
    rng = np.random.default_rng(seed)
    first = rng.normal(mean_a, known_std_a, (n_simulations, sample_size_a))
    second = rng.normal(mean_b, known_std_b, (n_simulations, sample_size_b))
    difference = first.mean(axis=1) - second.mean(axis=1)
    standard_error = np.sqrt(known_std_a ** 2 / sample_size_a +
                             known_std_b ** 2 / sample_size_b)
    statistic = difference / standard_error
    pvalue = 2 * stats.norm.sf(np.abs(statistic))
    return pd.DataFrame({"Z-Statistic": statistic, "P-Value": pvalue,
                         "Reject Null": pvalue < alpha,
                         "Mean Difference": difference})


def _test_result(name, family, statistic, pvalue, alpha, alternative,
                 effect=None, effect_name=None, interval=None, sizes=(),
                 warnings=(), details=None, ci_estimand=None, ci_method=None):
    lower, upper = (None, None) if interval is None else (float(interval.low), float(interval.high))
    if not np.isfinite(statistic) or not np.isfinite(pvalue):
        raise ValueError(f"{name} is undefined for these samples")
    return StatTestResult(name, family, float(statistic), float(pvalue),
                          bool(pvalue < alpha), alpha, alternative,
                          None if effect is None else float(effect), effect_name,
                          lower, upper, 1 - alpha if interval is not None else None,
                          tuple(sizes), tuple(warnings), {} if details is None else details,
                          ci_estimand, ci_method)


def _percentile_interval(samples, statistic, alpha, alternative, n_bootstrap, seed,
                         lower_bound=-np.inf, upper_bound=np.inf):
    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 100:
        raise ValueError("n_bootstrap must be an integer of at least 100")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_bootstrap):
        draws = [sample[rng.integers(0, len(sample), len(sample))] for sample in samples]
        value = statistic(*draws)
        if np.isfinite(value):
            estimates.append(value)
    if len(estimates) < n_bootstrap // 2:
        raise ValueError("bootstrap statistic is undefined for too many resamples")
    if alternative == "greater":
        return SimpleNamespace(low=np.quantile(estimates, alpha), high=upper_bound)
    if alternative == "less":
        return SimpleNamespace(low=lower_bound, high=np.quantile(estimates, 1 - alpha))
    return SimpleNamespace(low=np.quantile(estimates, alpha / 2),
                           high=np.quantile(estimates, 1 - alpha / 2))


def one_sample_ttest(values, popmean=0.0, alpha=0.05, alternative="two-sided") -> StatTestResult:
    """Test a population mean and report Cohen's d and mean-difference CI."""
    sample = validate_numeric_1d(values)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if not np.isfinite(popmean) or sample.std(ddof=1) == 0:
        raise ValueError("popmean must be finite and sample variation positive")
    test = stats.ttest_1samp(sample, popmean, alternative=alternative)
    ci = test.confidence_interval(1 - alpha)
    interval = type(ci)(ci.low - popmean, ci.high - popmean)
    return _test_result("one_sample_t", "parametric", test.statistic, test.pvalue,
                        alpha, alternative, (sample.mean() - popmean) / sample.std(ddof=1),
                        "cohen_d", interval, (len(sample),),
                        ci_estimand="mean_minus_popmean", ci_method="student_t")


def paired_ttest(x, y, alpha=0.05, alternative="two-sided") -> StatTestResult:
    """Test the mean paired difference x - y, preserving pandas alignment."""
    first, second = validate_paired_1d(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    difference = first - second
    if difference.std(ddof=1) == 0:
        raise ValueError("paired differences need positive variation")
    test = stats.ttest_rel(first, second, alternative=alternative)
    return _test_result("paired_t", "parametric", test.statistic, test.pvalue,
                        alpha, alternative, difference.mean() / difference.std(ddof=1),
                        "cohen_dz", test.confidence_interval(1 - alpha), (len(first),),
                        ci_estimand="mean_paired_difference", ci_method="student_t")


def two_sample_ttest(x, y, equal_var=False, alpha=0.05,
                     alternative="two-sided") -> StatTestResult:
    """Test mean(x) - mean(y), using Welch's test by default."""
    first, second = validate_groups(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if not isinstance(equal_var, bool) or first.var(ddof=1) + second.var(ddof=1) == 0:
        raise ValueError("equal_var must be Boolean and samples need variation")
    test = stats.ttest_ind(first, second, equal_var=equal_var, alternative=alternative)
    pooled = np.sqrt(((len(first) - 1) * first.var(ddof=1) +
                      (len(second) - 1) * second.var(ddof=1)) /
                     (len(first) + len(second) - 2))
    correction = 1 - 3 / (4 * (len(first) + len(second)) - 9)
    return _test_result("student_t" if equal_var else "welch_t", "parametric",
                        test.statistic, test.pvalue, alpha, alternative,
                        correction * (first.mean() - second.mean()) / pooled,
                        "hedges_g", test.confidence_interval(1 - alpha),
                        (len(first), len(second)), ci_estimand="mean_difference",
                        ci_method="student_t" if equal_var else "welch_t")


def mann_whitney_test(x, y, alpha=0.05, alternative="two-sided",
                      n_bootstrap=1000, seed=42) -> StatTestResult:
    """Test distributional equality and report probability of superiority."""
    first, second = validate_groups(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    test = stats.mannwhitneyu(first, second, alternative=alternative)
    superiority = test.statistic / (len(first) * len(second))
    interval = _percentile_interval(
        (first, second),
        lambda a, b: (np.count_nonzero(a[:, None] > b[None, :]) +
                      0.5 * np.count_nonzero(a[:, None] == b[None, :])) / (len(a) * len(b)),
        alpha, alternative, n_bootstrap, seed, lower_bound=0.0, upper_bound=1.0)
    shift = float(np.median((first[:, None] - second[None, :]).ravel()))
    return _test_result("mann_whitney_u", "nonparametric", test.statistic,
                        test.pvalue, alpha, alternative,
                        superiority, "probability_superiority", interval,
                        sizes=(len(first), len(second)),
                        details={"cliffs_delta": 2 * superiority - 1,
                                 "hodges_lehmann_shift": shift,
                                 "shift_assumption": "interpret as a location shift only when distribution shapes are comparable"},
                        ci_estimand="probability_superiority", ci_method="independent_percentile_bootstrap")


def kruskal_wallis_test(*groups, alpha=0.05) -> StatTestResult:
    """Compare three or more independent groups using rank locations."""
    samples = validate_groups(*groups, min_groups=3)
    alpha = validate_alpha(alpha)
    test = stats.kruskal(*samples)
    n, k = sum(map(len, samples)), len(samples)
    return _test_result("kruskal_wallis", "nonparametric", test.statistic,
                        test.pvalue, alpha, "two-sided", max(0, (test.statistic - k + 1) / (n - k)),
                        "epsilon_squared", sizes=tuple(map(len, samples)))


def friedman_test(*blocks, alpha=0.05) -> StatTestResult:
    """Compare three or more treatments measured on the same blocks."""
    samples = validate_groups(*blocks, min_groups=3)
    if len(set(map(len, samples))) != 1:
        raise ValueError("Friedman samples must have equal block counts")
    alpha = validate_alpha(alpha)
    test = stats.friedmanchisquare(*samples)
    return _test_result("friedman", "nonparametric", test.statistic, test.pvalue,
                        alpha, "two-sided", test.statistic / (len(samples[0]) * (len(samples) - 1)),
                        "kendall_w", sizes=tuple(map(len, samples)))


def variance_homogeneity_test(*groups, method="levene", center="median",
                              alpha=0.05) -> StatTestResult:
    """Check group spread; Levene with median center is Brown–Forsythe."""
    samples = validate_groups(*groups)
    alpha = validate_alpha(alpha)
    if method == "levene":
        if center not in ("mean", "median", "trimmed"):
            raise ValueError("center must be 'mean', 'median', or 'trimmed'")
        test = stats.levene(*samples, center=center)
    elif method == "fligner":
        test = stats.fligner(*samples)
    elif method == "bartlett":
        test = stats.bartlett(*samples)
    else:
        raise ValueError("method must be 'levene', 'fligner', or 'bartlett'")
    return _test_result(method, "parametric" if method == "bartlett" else "nonparametric",
                        test.statistic, test.pvalue, alpha, "two-sided",
                        sizes=tuple(map(len, samples)), details={"center": center} if method == "levene" else None)


def correlation_test(x, y, method="pearson", alpha=0.05,
                     alternative="two-sided", n_bootstrap=1000,
                     seed=42) -> StatTestResult:
    """Report correlation with Fisher or paired percentile-bootstrap interval."""
    first, second = validate_paired_1d(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if len(first) < 3 or first.std() == 0 or second.std() == 0:
        raise ValueError("correlation needs at least three nonconstant pairs")
    if method == "pearson":
        test = stats.pearsonr(first, second, alternative=alternative)
        interval = test.confidence_interval(1 - alpha)
    elif method == "spearman":
        test, interval = stats.spearmanr(first, second, alternative=alternative), None
    elif method == "kendall":
        test, interval = stats.kendalltau(first, second, alternative=alternative), None
    else:
        raise ValueError("method must be 'pearson', 'spearman', or 'kendall'")
    if method != "pearson" and n_bootstrap:
        if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 100:
            raise ValueError("n_bootstrap must be zero or at least 100")
        rng = np.random.default_rng(seed)
        correlations = []
        for _ in range(n_bootstrap):
            indices = rng.integers(0, len(first), len(first))
            sample_x, sample_y = first[indices], second[indices]
            if np.unique(sample_x).size > 1 and np.unique(sample_y).size > 1:
                coefficient = (stats.spearmanr(sample_x, sample_y).statistic if method == "spearman"
                               else stats.kendalltau(sample_x, sample_y).statistic)
                if np.isfinite(coefficient):
                    correlations.append(coefficient)
        if len(correlations) < max(50, n_bootstrap // 2):
            raise ValueError("too many degenerate bootstrap correlation samples")
        if alternative == "greater":
            interval = SimpleNamespace(low=np.quantile(correlations, alpha), high=1.0)
        elif alternative == "less":
            interval = SimpleNamespace(low=-1.0, high=np.quantile(correlations, 1 - alpha))
        else:
            interval = SimpleNamespace(low=np.quantile(correlations, alpha / 2),
                                       high=np.quantile(correlations, 1 - alpha / 2))
    return _test_result(method, "parametric" if method == "pearson" else "nonparametric",
                        test.statistic, test.pvalue, alpha, alternative, test.statistic,
                        method, interval, (len(first),),
                        ci_estimand=method if interval is not None else None,
                        ci_method=("fisher_z" if method == "pearson" else
                                   "paired_percentile_bootstrap") if interval is not None else None)


def bootstrap_ci(values, statistic=np.mean, confidence_level=0.95,
                 n_resamples=2000, method="BCa", seed=42) -> BootstrapResult:
    """Return a reproducible one-sample bootstrap interval."""
    sample = validate_numeric_1d(values, min_size=3)
    if not 0 < confidence_level < 1 or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("confidence_level must be in (0,1) and n_resamples at least 100")
    if method not in ("BCa", "percentile", "basic"):
        raise ValueError("method must be 'BCa', 'percentile', or 'basic'")
    result = stats.bootstrap((sample,), statistic, confidence_level=confidence_level,
                             n_resamples=n_resamples, method=method,
                             random_state=np.random.default_rng(seed))
    if not np.isfinite([result.confidence_interval.low,
                        result.confidence_interval.high]).all():
        raise ValueError("bootstrap interval is undefined for these data; try a different statistic or method")
    return BootstrapResult(float(statistic(sample)), float(result.confidence_interval.low),
                           float(result.confidence_interval.high), confidence_level,
                           n_resamples, method,
                           tuple(float(value) for value in result.bootstrap_distribution))


def ecdf_with_bands(values, alpha=0.05) -> pd.DataFrame:
    """Return ECDF and distribution-free DKW confidence bands."""
    sample = np.sort(validate_numeric_1d(values))
    alpha = validate_alpha(alpha)
    ecdf = np.arange(1, len(sample) + 1) / len(sample)
    radius = np.sqrt(np.log(2 / alpha) / (2 * len(sample)))
    return pd.DataFrame({"value": sample, "ecdf": ecdf,
                         "dkw_lower": np.maximum(0, ecdf - radius),
                         "dkw_upper": np.minimum(1, ecdf + radius)})


def one_sample_ztest(values, popmean=0.0, pop_std=None, alpha=0.05,
                     alternative="two-sided") -> StatTestResult:
    """Test a mean when population standard deviation is externally known."""
    sample = validate_numeric_1d(values)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if pop_std is None or not np.isfinite(pop_std) or pop_std <= 0 or not np.isfinite(popmean):
        raise ValueError("known pop_std must be positive and popmean finite")
    z = (sample.mean() - popmean) / (pop_std / np.sqrt(len(sample)))
    pvalue = (2 * stats.norm.sf(abs(z)) if alternative == "two-sided" else
              stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z))
    distance = stats.norm.ppf(1 - alpha / (2 if alternative == "two-sided" else 1)) * pop_std / np.sqrt(len(sample))
    difference = sample.mean() - popmean
    interval = SimpleNamespace(low=difference - distance if alternative != "less" else -np.inf,
                               high=difference + distance if alternative != "greater" else np.inf)
    return _test_result("one_sample_z", "parametric", z, pvalue, alpha,
                        alternative, (sample.mean() - popmean) / pop_std,
                        "standardized_mean_difference", interval, (len(sample),),
                        ci_estimand="mean_minus_popmean", ci_method="known_variance_normal")


def wilcoxon_signed_rank_test(x, y=None, alpha=0.05,
                              alternative="two-sided", zero_method="wilcox",
                              n_bootstrap=1000, seed=42) -> StatTestResult:
    """Test symmetric paired differences with signed ranks and pseudomedian."""
    difference = (validate_numeric_1d(x) if y is None else
                  np.subtract(*validate_paired_1d(x, y)))
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if np.all(difference == 0):
        raise ValueError("signed-rank test needs a nonzero difference")
    if zero_method not in ("wilcox", "pratt", "zsplit"):
        raise ValueError("zero_method must be 'wilcox', 'pratt', or 'zsplit'")
    test = stats.wilcoxon(difference, alternative=alternative, zero_method=zero_method)
    nonzero = difference[difference != 0]
    ranks = stats.rankdata(np.abs(nonzero))
    rank_biserial = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
    def pseudomedian(values):
        walsh = (values[:, None] + values[None, :]) / 2
        return float(np.median(walsh[np.triu_indices(len(values))]))
    interval = _percentile_interval((difference,), pseudomedian, alpha,
                                    alternative, n_bootstrap, seed)
    return _test_result("wilcoxon_signed_rank", "nonparametric", test.statistic,
                        test.pvalue, alpha, alternative, pseudomedian(difference),
                        "hodges_lehmann_pseudomedian", interval,
                        sizes=(len(difference),),
                        details={"n_nonzero": len(nonzero),
                                 "rank_biserial_nonzero": rank_biserial,
                                 "median_paired_difference": float(np.median(difference)),
                                 "zero_method": zero_method,
                                 "assumption": "paired differences symmetric about the hypothesized center"},
                        ci_estimand="hodges_lehmann_pseudomedian",
                        ci_method="paired_percentile_bootstrap")


def sign_test(x, y=None, median_null=0.0, alpha=0.05,
              alternative="two-sided") -> StatTestResult:
    """Exact binomial sign test, discarding differences equal to the null."""
    difference = (validate_numeric_1d(x) if y is None else
                  np.subtract(*validate_paired_1d(x, y))) - median_null
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if not np.isfinite(median_null):
        raise ValueError("median_null must be finite")
    nonzero = difference[difference != 0]
    if not len(nonzero):
        raise ValueError("sign test needs a nonzero difference")
    positive = int((nonzero > 0).sum())
    test = stats.binomtest(positive, len(nonzero), 0.5, alternative=alternative)
    return _test_result("sign", "nonparametric", positive, test.pvalue,
                        alpha, alternative, positive / len(nonzero),
                        "positive_fraction", sizes=(len(nonzero),))


def ks_two_sample_test(x, y, alpha=0.05,
                       alternative="two-sided") -> StatTestResult:
    """Two-sample Kolmogorov–Smirnov distribution comparison."""
    first, second = validate_groups(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    test = stats.ks_2samp(first, second, alternative=alternative)
    return _test_result("ks_two_sample", "nonparametric", test.statistic,
                        test.pvalue, alpha, alternative,
                        sizes=(len(first), len(second)))


def brunner_munzel_test(x, y, alpha=0.05,
                        alternative="two-sided") -> StatTestResult:
    """Rank-based stochastic-order test without equal-spread requirement."""
    first, second = validate_groups(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    test = stats.brunnermunzel(first, second, alternative=alternative)
    if not np.isfinite(test.statistic) or not np.isfinite(test.pvalue):
        raise ValueError("Brunner–Munzel test is undefined for these samples")
    superiority = stats.mannwhitneyu(first, second).statistic / (len(first) * len(second))
    return _test_result("brunner_munzel", "nonparametric", test.statistic,
                        test.pvalue, alpha, alternative, superiority,
                        "probability_superiority", sizes=(len(first), len(second)))


def oneway_anova_test(*groups, equal_var=False, alpha=0.05) -> StatTestResult:
    """Compare three or more independent means; Welch by default."""
    samples = validate_groups(*groups, min_groups=3)
    alpha = validate_alpha(alpha)
    if not isinstance(equal_var, bool):
        raise ValueError("equal_var must be Boolean")
    if equal_var:
        test = stats.f_oneway(*samples)
        statistic, pvalue = test.statistic, test.pvalue
    else:
        from statsmodels.stats.oneway import anova_oneway
        test = anova_oneway(samples, use_var="unequal")
        statistic, pvalue = test.statistic, test.pvalue
    if not np.isfinite(statistic) or not np.isfinite(pvalue):
        raise ValueError("ANOVA is undefined for these samples")
    all_values = np.concatenate(samples)
    grand_mean = all_values.mean()
    between = sum(len(group) * (group.mean() - grand_mean) ** 2 for group in samples)
    total = sum((all_values - grand_mean) ** 2)
    within = total - between
    omega_squared = ((between - (len(samples) - 1) * within / (len(all_values) - len(samples))) /
                     (total + within / (len(all_values) - len(samples)))) if equal_var else None
    return _test_result("oneway_anova" if equal_var else "welch_anova",
                        "parametric", statistic, pvalue, alpha, "two-sided",
                        between / total if total else 0.0, "eta_squared_descriptive",
                        sizes=tuple(map(len, samples)),
                        details={"omega_squared": max(0.0, omega_squared) if omega_squared is not None else None})


def permutation_two_sample_test(x, y, statistic=None, n_resamples=2000,
                                alpha=0.05, alternative="two-sided",
                                seed=42) -> StatTestResult:
    """Permutation test for independent samples, defaulting to mean difference."""
    first, second = validate_groups(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if statistic is None:
        statistic = lambda a, b: np.mean(a) - np.mean(b)
    if not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer of at least 100")
    result = stats.permutation_test((first, second), statistic,
                                    permutation_type="independent",
                                    n_resamples=n_resamples, alternative=alternative,
                                    random_state=np.random.default_rng(seed))
    return _test_result("permutation_two_sample", "nonparametric",
                        result.statistic, result.pvalue, alpha, alternative,
                        result.statistic, "statistic_difference",
                        sizes=(len(first), len(second)))


def kde_density(values, grid_points=200, bw_method="scott") -> pd.DataFrame:
    """Estimate one-dimensional kernel density on a finite grid."""
    sample = validate_numeric_1d(values, min_size=3)
    if sample.std() == 0 or not isinstance(grid_points, int) or grid_points < 2:
        raise ValueError("KDE needs nonconstant values and at least two grid points")
    density = stats.gaussian_kde(sample, bw_method=bw_method)
    grid = np.linspace(sample.min(), sample.max(), grid_points)
    return pd.DataFrame({"value": grid, "density": density(grid)})


def lowess_smooth(x, y, frac=0.3, it=3) -> pd.DataFrame:
    """LOWESS fitted curve, sorted by x, for exploratory use."""
    first, second = validate_paired_1d(x, y)
    if not 0 < frac <= 1 or not isinstance(it, int) or it < 0:
        raise ValueError("frac must be in (0,1] and it nonnegative")
    from statsmodels.nonparametric.smoothers_lowess import lowess
    result = lowess(second, first, frac=frac, it=it, return_sorted=True)
    return pd.DataFrame(result, columns=["x", "fitted"])


def normality_test(values, method="shapiro", alpha=0.05) -> StatTestResult:
    """Test normality with Shapiro, D'Agostino–Pearson, or Anderson–Darling."""
    sample = validate_numeric_1d(values, min_size=3)
    alpha = validate_alpha(alpha)
    if method == "shapiro":
        test = stats.shapiro(sample)
    elif method == "dagostino":
        if len(sample) < 8:
            raise ValueError("D'Agostino test needs at least eight observations")
        test = stats.normaltest(sample)
    elif method == "anderson":
        from statsmodels.stats.diagnostic import normal_ad
        statistic, pvalue = normal_ad(sample)
        test = SimpleNamespace(statistic=statistic, pvalue=pvalue)
    else:
        raise ValueError("method must be 'shapiro', 'dagostino', or 'anderson'")
    return _test_result(method, "parametric", test.statistic, test.pvalue,
                        alpha, "two-sided", sizes=(len(sample),))


def two_sample_ztest(x, y, std_x, std_y, alpha=0.05,
                     alternative="two-sided") -> StatTestResult:
    """Test mean(x) - mean(y) with externally known population scales."""
    first, second = validate_groups(x, y)
    alpha, alternative = validate_alpha(alpha), validate_alternative(alternative)
    if not np.isfinite(std_x) or not np.isfinite(std_y) or std_x <= 0 or std_y <= 0:
        raise ValueError("known population standard deviations must be positive")
    difference = first.mean() - second.mean()
    standard_error = np.sqrt(std_x ** 2 / len(first) + std_y ** 2 / len(second))
    z = difference / standard_error
    pvalue = (2 * stats.norm.sf(abs(z)) if alternative == "two-sided" else
              stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z))
    distance = stats.norm.ppf(1 - alpha / (2 if alternative == "two-sided" else 1)) * standard_error
    interval = SimpleNamespace(low=difference - distance if alternative != "less" else -np.inf,
                               high=difference + distance if alternative != "greater" else np.inf)
    return _test_result("two_sample_z", "parametric", z, pvalue, alpha,
                        alternative, difference, "mean_difference", interval,
                        (len(first), len(second)), ci_estimand="mean_difference",
                        ci_method="known_variance_normal")


def correlation_matrix_with_pvalues(frame, method="pearson",
                                    p_adjust="fdr_bh"):
    """Return correlations, raw p-values, and adjusted p-values for a table."""
    if not isinstance(frame, pd.DataFrame) or frame.shape[1] < 2 or not frame.columns.is_unique:
        raise ValueError("frame must have at least two uniquely named columns")
    if frame.isna().any().any():
        raise ValueError("handle missing rows before correlation testing")
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError("method must be 'pearson', 'spearman', or 'kendall'")
    if p_adjust not in ("holm", "bonferroni", "fdr_bh"):
        raise ValueError("p_adjust must be 'holm', 'bonferroni', or 'fdr_bh'")
    columns = list(frame.columns)
    n = len(columns)
    coefficients = np.eye(n)
    raw = np.zeros((n, n))
    pairs = []
    for row in range(n):
        for column in range(row + 1, n):
            test = correlation_test(frame.iloc[:, row], frame.iloc[:, column],
                                    method=method, n_bootstrap=0)
            coefficients[row, column] = coefficients[column, row] = test.statistic
            raw[row, column] = raw[column, row] = test.pvalue
            pairs.append((row, column))
    adjusted = np.zeros((n, n))
    corrected = multipletests([raw[row, column] for row, column in pairs], method=p_adjust)[1]
    for (row, column), value in zip(pairs, corrected):
        adjusted[row, column] = adjusted[column, row] = value
    return tuple(pd.DataFrame(values, index=columns, columns=columns)
                 for values in (coefficients, raw, adjusted))


def compare_two_groups(x, y, paired=False, alpha=0.05):
    """Show parametric and rank-based results side by side, without auto-selection."""
    if not isinstance(paired, bool):
        raise ValueError("paired must be Boolean")
    first, second = (validate_paired_1d(x, y) if paired else validate_groups(x, y))
    if len(first) < 3 or len(second) < 3:
        raise ValueError("group comparison diagnostics need at least three values per group")
    return {
        "parametric": paired_ttest(first, second, alpha=alpha) if paired else
                      two_sample_ttest(first, second, alpha=alpha),
        "nonparametric": wilcoxon_signed_rank_test(first, second, alpha=alpha) if paired else
                         mann_whitney_test(first, second, alpha=alpha),
        "normality_x": None if paired else normality_test(first, alpha=alpha),
        "normality_y": None if paired else normality_test(second, alpha=alpha),
        "normality_difference": normality_test(first - second, alpha=alpha) if paired else None,
        "variance": None if paired else variance_homogeneity_test(first, second, alpha=alpha),
    }


def posthoc_pairwise_test(groups, labels=None, method="tukey", p_adjust="holm",
                          alpha=0.05) -> PostHocResult:
    """Compare groups; Tukey and Games–Howell include familywise correction."""
    samples = validate_groups(*groups, min_groups=3)
    alpha = validate_alpha(alpha)
    if labels is None:
        labels = [f"group_{i + 1}" for i in range(len(samples))]
    if len(labels) != len(samples) or len(set(labels)) != len(labels):
        raise ValueError("labels must be unique and match groups")
    if method not in ("tukey", "games_howell", "dunn", "wilcoxon"):
        raise ValueError("method must be 'tukey', 'games_howell', 'dunn', or 'wilcoxon'")
    if p_adjust not in ("holm", "bonferroni", "fdr_bh"):
        raise ValueError("p_adjust must be 'holm', 'bonferroni', or 'fdr_bh'")
    if method == "wilcoxon" and len(set(map(len, samples))) != 1:
        raise ValueError("pairwise Wilcoxon groups must have equal paired lengths")
    pairs = list(combinations(range(len(samples)), 2))
    rows = []
    if method == "tukey":
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
        test = pairwise_tukeyhsd(np.concatenate(samples),
                                 np.concatenate([[i] * len(s) for i, s in enumerate(samples)]),
                                 alpha=alpha)
        for index, (i, j) in enumerate(pairs):
            rows.append((labels[i], labels[j], float("nan"),
                         float(test.meandiffs[index]), float(test.pvalues[index]),
                         float(test.pvalues[index]), bool(test.reject[index]),
                         float(test.confint[index, 0]), float(test.confint[index, 1])))
    else:
        raw = []
        if method == "dunn":
            all_values = np.concatenate(samples)
            ranks = stats.rankdata(all_values)
            _, counts = np.unique(all_values, return_counts=True)
            n = len(all_values)
            variance = n * (n + 1) / 12 - np.sum(counts ** 3 - counts) / (12 * (n - 1))
            if variance <= 0:
                raise ValueError("Dunn test needs variation across groups")
            offsets = np.cumsum([0] + [len(s) for s in samples])
            mean_ranks = [ranks[offsets[i]:offsets[i + 1]].mean() for i in range(len(samples))]
        for i, j in pairs:
            first, second = samples[i], samples[j]
            if method == "games_howell":
                variance_i, variance_j = first.var(ddof=1), second.var(ddof=1)
                se2 = variance_i / len(first) + variance_j / len(second)
                if se2 == 0:
                    raise ValueError("Games–Howell needs variation in compared groups")
                df = se2 ** 2 / ((variance_i / len(first)) ** 2 / (len(first) - 1) +
                                 (variance_j / len(second)) ** 2 / (len(second) - 1))
                difference = second.mean() - first.mean()
                statistic = abs(difference) / np.sqrt(se2)
                pvalue = stats.studentized_range.sf(np.sqrt(2) * statistic,
                                                     len(samples), df)
                distance = stats.studentized_range.ppf(1 - alpha, len(samples), df) * np.sqrt(se2 / 2)
                interval = (difference - distance, difference + distance)
            elif method == "dunn":
                difference = mean_ranks[j] - mean_ranks[i]
                statistic = difference / np.sqrt(variance * (1 / len(first) + 1 / len(second)))
                pvalue = 2 * stats.norm.sf(abs(statistic))
                interval = (float("nan"), float("nan"))
            else:
                difference = np.median(second - first)
                if np.all(second == first):
                    raise ValueError("pairwise Wilcoxon needs a nonzero paired difference")
                result = stats.wilcoxon(second - first)
                statistic, pvalue = result.statistic, result.pvalue
                interval = (float("nan"), float("nan"))
            raw.append(pvalue)
            rows.append([labels[i], labels[j], statistic, difference, pvalue,
                         float("nan"), False, *interval])
        corrected = (np.asarray(raw) if method == "games_howell" else
                     multipletests(raw, alpha=alpha, method=p_adjust)[1])
        for row, value in zip(rows, corrected):
            row[5], row[6] = float(value), bool(value < alpha)
    columns = ("group_a", "group_b", "statistic", "diff", "pvalue",
               "pvalue_adjusted", "reject_null", "ci_lower", "ci_upper")
    return PostHocResult(method, pd.DataFrame(rows, columns=columns))
