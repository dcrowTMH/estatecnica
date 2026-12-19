# Inference API guide

Use the public `estatecnica.tabular` and `estatecnica.categorical` imports in
notebooks. Handle missing values and decide whether rows are independent or
paired before calling a test. Paired pandas Series must have identical indices.
All tests return a `StatTestResult`; `ci_estimand` and `ci_method` describe the
interval separately from `effect_size_name`.

## Independent numeric groups

```python
from estatecnica.tabular import two_sample_ttest, mann_whitney_test

a = [4, 5, 6, 7, 8]
b = [2, 3, 4, 5, 7]
mean_result = two_sample_ttest(a, b)  # Welch by default
rank_result = mann_whitney_test(a, b, n_bootstrap=1000, seed=42)

print(mean_result.ci_estimand, mean_result.ci_lower, mean_result.ci_upper)
print(rank_result.effect_size_name, rank_result.effect_size)
print(rank_result.details["cliffs_delta"])
```

Welch's interval estimates `mean(a) - mean(b)`. Mann–Whitney tests equality
of distributions and reports `P(A > B) + 0.5 P(A = B)`; its percentile
bootstrap interval estimates that probability. The reported Hodges–Lehmann
pairwise shift has a location-shift interpretation only when distribution
shapes are comparable. These quantities answer different questions.

## Paired numeric observations

```python
from estatecnica.tabular import paired_ttest, wilcoxon_signed_rank_test, sign_test

before = [10, 12, 13, 10, 15, 13]
after = [9, 10, 12, 11, 12, 11]
mean_change = paired_ttest(after, before)
pseudomedian_change = wilcoxon_signed_rank_test(
    after, before, n_bootstrap=1000, seed=42
)
direction_only = sign_test(after, before)
```

All paired results use `first - second`. Signed-rank inference assumes the
distribution of paired differences is symmetric around its hypothesized
center. Its result contains the Hodges–Lehmann pseudomedian, a percentile
bootstrap interval obtained by resampling whole paired differences, and a
rank-biserial effect computed from nonzero differences. The sign test does
not need the symmetry assumption, but discards magnitude information.

## Three or more groups

```python
from estatecnica.tabular import oneway_anova_test, posthoc_pairwise_test

groups = ([2, 3, 4, 5], [4, 5, 6, 7], [7, 8, 9, 10])
omnibus = oneway_anova_test(*groups)  # Welch ANOVA
pairs = posthoc_pairwise_test(groups, method="games_howell")
print(pairs.comparisons)
```

Tukey and Games–Howell p-values already account for the comparison family.
Dunn and paired Wilcoxon use the requested `p_adjust` method (Holm by
default). For independent parametric comparisons, choose Games–Howell when
group spreads differ. Pairwise `diff` is `group_b - group_a` for mean methods,
mean-rank difference for Dunn, and median paired difference for Wilcoxon.

## Categorical counts

```python
from estatecnica.categorical import (
    one_sample_proportion_test, two_sample_proportion_test,
    chi_square_independence_test, fisher_exact_test,
)

one = one_sample_proportion_test(18, 30, p0=0.5)  # exact test, Wilson CI
two = two_sample_proportion_test(18, 30, 12, 30)  # z test, Newcombe CI
table = [[18, 12], [12, 18]]
chi = chi_square_independence_test(table)
exact_2x2 = fisher_exact_test(table)
print(chi.test.warnings, chi.standardized_residuals)
```

`one_sample_proportion_test(method="ztest")` is available when its normal
approximation is appropriate. The Wilson interval is reported independently
of either exact or z test, so it is not an inversion of the exact test. Sparse
chi-square tables receive a warning when an expected count is below five;
consider Fisher's exact test for a small 2×2 table. Zero-margin chi-square
tables and zero pooled variance in two-proportion z tests raise `ValueError`.

## Resampling and simulations

```python
from estatecnica.tabular import bootstrap_ci
from estatecnica.categorical import simulate_two_sample_proportion_test

interval = bootstrap_ci([2, 3, 4, 5, 8], n_resamples=2000, seed=42)
trials = simulate_two_sample_proportion_test(
    n_a=50, n_b=50, true_p_a=0.5, true_p_b=0.5, seed=42
)
rejection_rate = trials.loc[trials["Valid Test"], "Reject Null"].mean()
```

`bootstrap_ci` uses BCa by default and raises if its limits are undefined.
Simulation rejection rates should be computed over valid draws; the two-sample
proportion simulator marks undefined pooled-variance draws explicitly.

The [parametric versus nonparametric notebook](../../notebooks/showcase/statistics/parametric_vs_nonparametric.ipynb)
contains an executable walkthrough.
