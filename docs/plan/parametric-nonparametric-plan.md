# Parametric & Non-Parametric Statistical Methods Plan

Date: 2026-12-19
Status: Core inference and reviewed follow-up increment implemented; broader extensions remain planned
Target Domains: `estatecnica.core`, `estatecnica.tabular`, `estatecnica.categorical`

## Goal Description

Build a comprehensive, reusable **parametric and non-parametric inference** layer across `estatecnica`—populating the structural placeholders in `core/` and `categorical/`, expanding `tabular/stats_tests.py` beyond `simulate_one_sample_ttest`, and promoting the remaining exploratory simulations from [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb) and [categorial_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb) into tested library code.

Every test returns a structured result dataclass containing the test statistic, $p$-value, **effect size**, **confidence interval** (where applicable), sample sizes, and assumption diagnostics—rather than bare $p$-values or print-only output.

## Implementation Progress

Implemented in `core`, `tabular`, and `categorical`: shared result types and
validation; one- and two-sample numeric tests; rank tests; Welch ANOVA,
Kruskal–Wallis, Friedman, and Tukey/Games–Howell/Dunn/paired Wilcoxon
comparisons; correlation and resampling helpers; contingency, proportion,
Fisher, McNemar, and Cochran tests; optional plotting helpers. The new
showcase notebook uses stable package imports. Adjusted Pearson residuals
are returned for chi-square independence.

Seeded z-test, Welch t-test, exact-binomial, chi-square goodness-of-fit, and
chi-square independence simulations are now available as package helpers.
The reviewed follow-up increment adds rank-based effect estimates and seeded
intervals, explicit interval estimands and methods, Fisher ANOVA omega-squared,
proportion test choices, two-sample proportion simulation, and reference cases
for edge behavior. Both older simulation notebooks now call package helpers
for their calculations and execute successfully. The original broad comparison
table below remains a longer-term roadmap: repeated-measures ANOVA, Nemenyi,
and additional exact interval variants are not yet implemented.
The guided comparison helper currently returns both methods and diagnostics;
it does not choose a test automatically based on diagnostic p-values.

---

## Comparison with Industrial Standards

| Comparison / Task | Parametric Standard | Non-Parametric / Distribution-Free Standard | Industrial Standards Added Beyond Naive Wrappers |
| --- | --- | --- | --- |
| **1-Sample Location** | One-sample $t$-test (`ttest_1samp`), One-sample $z$-test | **Wilcoxon Signed-Rank**, **Sign Test** (no symmetry assumption), **Bootstrap BCa CI** | **Hodges–Lehmann pseudomedian**, Cohen's $d$ / rank-biserial effect size, exact & bootstrap CIs. |
| **2-Sample Paired** | Paired $t$-test (`ttest_rel`) | **Wilcoxon Signed-Rank** (paired), **Sign Test**, **McNemar's Test** (binary paired) | Paired difference CI, matched-pairs rank-biserial correlation, McNemar exact/continuity options. |
| **2-Sample Independent** | **Welch's $t$-test** (default) & pooled Student $t$-test, 2-sample $z$-test | **Mann–Whitney $U$**, **Brunner–Munzel** (stochastic dominance without equal-variance assumption), **2-sample KS**, **Permutation Test** | **Welch $t$ as default** (industrial consensus over Student $t$); **Hedges' $g$** (bias-corrected Cohen's $d$); **Cliff's $\delta$** & **rank-biserial $r$**. |
| **$k \ge 3$ Independent** | **Welch ANOVA** (`anova_oneway`), Fisher One-way ANOVA | **Kruskal–Wallis $H$ Test** | **Post-hoc comparisons**: **Tukey HSD**, **Games–Howell** (unequal variance), **Dunn's test** with Holm/BH correction; $\eta^2$, $\omega^2$, and $\varepsilon^2$ effect sizes. |
| **$k \ge 3$ Repeated / Blocked** | Repeated-measures ANOVA (`AnovaRM`) | **Friedman Test**, **Cochran's $Q$** (binary) | **Kendall's $W$** concordance + pairwise Wilcoxon / Nemenyi post-hoc with multiplicity adjustment. |
| **Correlation & Association** | **Pearson $r$** (with Fisher-$z$ CI) | **Spearman $\rho$**, **Kendall's $\tau_b$** | Confidence intervals for Pearson & bootstrap CIs for Spearman/Kendall; pairwise correlation matrix with $p$-values & Holm/FDR adjustment. |
| **Assumption Diagnostics** | Shapiro–Wilk, D'Agostino–Pearson $K^2$, Anderson–Darling, Bartlett | **Levene / Brown–Forsythe** (`center="median"`), **Fligner–Killeen** | Gatekeeper diagnostics + assumption-aware **`compare_groups`** helper that surfaces diagnostics and runs the appropriate parametric or non-parametric test. |
| **Categorical & Proportions** | 1- & 2-sample proportion $z$-test, **$\chi^2$ Independence & GoF** | **Binomial exact**, **Fisher's exact**, **McNemar**, **Cochran's $Q$** | **Wilson score & Newcombe CIs** (not naive Wald CIs), **Cochran rule check** (expected count $< 5$ warning), **standardized Pearson residuals**, **Cramér's $V$**, **$\phi$**, **Odds Ratio & Relative Risk + CIs**. |
| **Non-Parametric Curves & Resampling** | Parametric MLE/OLS reference | **BCa Bootstrap** (`scipy.stats.bootstrap`), **Permutation Tests**, **KDE**, **ECDF + DKW confidence bands**, **LOWESS** | Distribution-free inference for medians, trimmed means, ratios, and smooth nonlinear trends without assuming Gaussianity. |

---

## Decisions Already Reflected in Code

> [!IMPORTANT]
> **Shared `core/` and categorical modules**:
> `core/types.py` now defines `StatTestResult`, `PostHocResult`, `BootstrapResult`, and `CategoricalTestResult`; `categorical/` contains reusable tests and plots. Future methods should use these result contracts instead of creating parallel ones.

> [!IMPORTANT]
> **Relationship with `design-of-experiment-plan.md`**:
> [design-of-experiment-plan.md](../../docs/plan/design-of-experiment-plan.md) handles the product/DOE **experimentation lifecycle** (MDE power planning, Sample Ratio Mismatch, CUPED variance reduction, group-sequential peeking bounds, $2^k$ factorial designs, and bandits). This plan provides the **core statistical inference, effect sizes, assumption diagnostics, nonparametric tests, resampling, and categorical testing primitives** that both analysts and `experiments` build upon.

> [!IMPORTANT]
> **Welch's $t$-test / Brown–Forsythe as Safe Defaults**:
> Following modern applied statistics standards, two-sample independent $t$-tests default to `equal_var=False` (Welch's $t$-test) and Levene's test defaults to `center="median"` (Brown–Forsythe), while still allowing `equal_var=True` or `center="mean"` explicitly.

---

## Reviewed Implementation Increment (implemented)

The shared core types and most named tests were built first. The following
increment completed their statistical contracts before adding another broad
family of tests.

### 1. Audit existing results and edge cases

- Make every returned interval identify its estimand and method. For example,
  the two-sample Welch interval estimates the difference in means, whereas
  the Mann–Whitney effect is a probability of superiority. Do not imply that
  both intervals estimate the same quantity.
- Check one-sided alternatives against interval direction and confidence
  level. Return `-inf` or `inf` for an unbounded side where appropriate.
- Validate degenerate data before constructing results: constant samples,
  all-tied rank data, zero discordant pairs, empty contingency margins,
  zero pooled proportion variance, and bootstrap distributions that yield
  undefined BCa limits. Raise an informative `ValueError` or return an
  explicit warning when a method remains meaningful.
- Keep strict paired alignment: equal lengths and identical pandas indices.
  Missing rows must be handled by the caller before testing.
- Correct `PostHocResult` semantics: Tukey and Games–Howell p-values already
  control the comparison family; Dunn and paired Wilcoxon use the requested
  Holm, Bonferroni, or BH adjustment. Define `diff` as `group_b - group_a`
  for mean comparisons, mean-rank difference for Dunn, and median paired
  difference for Wilcoxon.

**Acceptance checks:** compare statistics, p-values, effect estimates, and
interval limits against direct SciPy/statsmodels calls and fixed reference
cases. Add tests for ties, zero counts, one-sided tests, invalid parameters,
and reproducible random seeds. Keep `uv run python -m unittest discover -s
tests` passing.

### 2. Complete effect sizes and intervals

- Add matched-pairs rank-biserial correlation and the Hodges–Lehmann
  pseudomedian to signed-rank results. Make the symmetry assumption explicit;
  the sign test remains the alternative when symmetry is not defensible.
- Add Cliff's delta (`2 * probability_superiority - 1`) to the independent
  rank comparison, while preserving probability of superiority as the main
  effect. Report an independent-samples Hodges–Lehmann shift only with a
  location-shift interpretation, not as a universal median difference.
- Add interval estimates for rank effects using paired or independent
  bootstrap resampling as appropriate, with a `seed`, a documented interval
  method, and clear handling of degenerate resamples. Do not label bootstrap
  intervals as exact.
- Add Fisher one-way ANOVA omega-squared. Keep Welch's descriptive eta-squared
  distinct from an inferential Welch-specific effect measure. Keep Kendall's
  W for Friedman.
- Preserve absent intervals as `None` rather than inventing a numerical CI
  for tests where the implementation does not support one.

**Acceptance checks:** hand-calculated small examples for rank-biserial,
Cliff's delta, pseudomedian, and omega-squared; seeded bootstrap repeatability;
paired resampling retains the original pairs.

### 3. Finish categorical inference and simulations

- Make one-sample proportion tests expose an explicit exact-binomial or
  asymptotic test choice while documenting the Wilson interval separately.
  Keep two-sample z-test plus Newcombe difference interval as the default,
  with a clear path to Fisher exact for small 2x2 tables.
- Check contingency expected counts and adjusted Pearson residuals, including
  sparse-table warnings and zero-margin failures. Retain observed category
  labels throughout results and plots.
- Add a seeded two-sample proportion simulation. Record invalid asymptotic
  draws explicitly rather than silently counting them as non-rejections.
- Compare promoted simulation outputs with the two exploratory notebooks,
  then replace duplicate notebook functions with stable package imports.
  Preserve the notebooks as teaching examples.

**Acceptance checks:** exact-binomial and Newcombe reference cases,
standardized residual calculation, null simulation rejection rates within a
predeclared Monte Carlo tolerance, and successful execution of both older
notebooks plus the new showcase.

### 4. Public API, examples, and completion criteria

- Split the current broad `tests/test_inference_foundation.py` coverage into
  focused `tests/core/`, `tests/tabular/`, and `tests/categorical/` cases once
  contracts stabilize. Document assumptions, estimands, interval methods,
  and finite-sample limitations beside each public function.
- Update README and the repository spec to show a two-group comparison,
  a paired comparison, a multi-group post-hoc workflow, and a categorical
  example. Plot functions must accept `show=False` and return axes.
- Execute the three statistics notebooks with `uv run jupyter nbconvert`
  and run the full test suite. Mark this plan complete only after the old
  notebooks use package imports and the public API is documented and tested.

**Default design choice:** keep `compare_two_groups` as a side-by-side report
of prespecified tests and diagnostics. Do not automatically select a test
from a Shapiro or Levene p-value: that would add an unplanned testing step and
hide the analysis decision.

---

## Proposed Architecture & File Changes

```mermaid
flowchart TB
    CORE["core/: types.py (StatTestResult, PostHocResult), validation.py, exceptions.py"]
    CORE --> TAB["tabular/stats_tests.py: parametric, nonparametric, assumptions, resampling, LOWESS/ECDF/KDE, t/z simulations"]
    CORE --> CAT["categorical/: transforms.py (contingency/collapsing), stats_tests.py (chi2/Fisher/McNemar/proportions + CIs + simulations)"]
    TAB --> TPLT["tabular/plotting.py: group comparison, ECDF+DKW, bootstrap dist, LOWESS"]
    CAT --> CPLT["categorical/plotting.py: mosaic/heatmap, observed-vs-expected, proportion CIs"]
```

---

### 1. Shared Core Layer (`estatecnica.core`)

#### [MODIFY] [exceptions.py](../../src/estatecnica/core/exceptions.py)
#### [MODIFY] [types.py](../../src/estatecnica/core/types.py)
#### [MODIFY] [validation.py](../../src/estatecnica/core/validation.py)
#### [MODIFY] [__init__.py](../../src/estatecnica/core/__init__.py)
- `StatTestResult` dataclass: `test_name`, `method_family` (`"parametric"` | `"nonparametric"`), `statistic`, `pvalue`, `reject_null`, `alpha`, `alternative`, `effect_size`, `effect_size_name`, `ci_lower`, `ci_upper`, `ci_level`, `sample_sizes`, `warnings: tuple[str, ...]`, `details: Dict[str, Any]`.
- `PostHocResult` dataclass: `method`, `comparisons: pd.DataFrame` (`group_a`, `group_b`, `statistic`, `diff`, `pvalue`, `pvalue_adjusted`, `reject_null`, `ci_lower`, `ci_upper`).
- Shared input validation helpers (`validate_numeric_1d`, `validate_paired_1d`, `validate_groups`, `validate_alpha`, `validate_alternative`).

---

### 2. Numeric Parametric & Non-Parametric Inference (`estatecnica.tabular`)

#### [MODIFY] [stats_tests.py](../../src/estatecnica/tabular/stats_tests.py)
Keep existing `simulate_one_sample_ttest` intact and add clean, composable functions:

1. **Assumption Diagnostics**:
   - `normality_test(values, method="shapiro"|"dagostino"|"anderson", alpha=0.05) -> StatTestResult`
   - `variance_homogeneity_test(*groups, method="levene"|"bartlett"|"fligner", center="median", alpha=0.05) -> StatTestResult`
2. **One-Sample & Paired Tests**:
   - `one_sample_ttest(values, popmean=0.0, alpha=0.05, alternative="two-sided") -> StatTestResult` (Cohen's $d$ + $t$-CI)
   - `one_sample_ztest(values, popmean=0.0, pop_std=..., alpha=0.05, alternative="two-sided") -> StatTestResult`
   - `wilcoxon_signed_rank_test(x, y=None, zero_method="wilcox", alpha=0.05, alternative="two-sided") -> StatTestResult` (matched-pairs rank-biserial + Hodges–Lehmann CI)
   - `sign_test(x, y=None, median_null=0.0, alpha=0.05, alternative="two-sided") -> StatTestResult`
   - `paired_ttest(x, y, alpha=0.05, alternative="two-sided") -> StatTestResult`
3. **Two-Sample Independent Tests**:
   - `two_sample_ttest(x, y, equal_var=False, alpha=0.05, alternative="two-sided") -> StatTestResult` (Welch default + Hedges' $g$ / Cohen's $d$ + CI)
   - `two_sample_ztest(x, y, std_x, std_y, alpha=0.05, alternative="two-sided") -> StatTestResult`
   - `mann_whitney_test(x, y, alpha=0.05, alternative="two-sided") -> StatTestResult` (rank-biserial $r$, Cliff's $\delta$, Hodges–Lehmann shift + CI)
   - `brunner_munzel_test(x, y, alpha=0.05, alternative="two-sided") -> StatTestResult` (stochastic superiority $P(X < Y) + 0.5 P(X=Y)$ without equal-variance assumption)
   - `ks_two_sample_test(x, y, alpha=0.05, alternative="two-sided") -> StatTestResult`
4. **Multi-Group ($k \ge 3$) & Post-Hoc**:
   - `oneway_anova_test(*groups, equal_var=False, alpha=0.05) -> StatTestResult` (Welch ANOVA default via `anova_oneway` or Fisher `f_oneway`, returning $\eta^2$ & $\omega^2$)
   - `kruskal_wallis_test(*groups, alpha=0.05) -> StatTestResult` (returning $\varepsilon^2$ effect size)
   - `friedman_test(*blocks, alpha=0.05) -> StatTestResult` (returning Kendall's $W$)
   - `posthoc_pairwise_test(groups, labels=None, method="tukey"|"games_howell"|"dunn"|"wilcoxon", p_adjust="holm", alpha=0.05) -> PostHocResult`
5. **Correlation**:
   - `correlation_test(x, y, method="pearson"|"spearman"|"kendall", alpha=0.05, alternative="two-sided", n_bootstrap=1000, seed=42) -> StatTestResult` (Fisher-$z$ CI for Pearson; BCa/percentile bootstrap CI for Spearman/Kendall)
   - `correlation_matrix_with_pvalues(df, method="pearson"|"spearman"|"kendall", p_adjust="fdr_bh") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`
6. **Resampling & Non-Parametric Curve / Distribution Estimation**:
   - `bootstrap_ci(values, statistic=np.mean, confidence_level=0.95, n_resamples=2000, method="BCa", seed=42) -> BootstrapResult`
   - `permutation_two_sample_test(x, y, statistic=None, n_resamples=2000, alternative="two-sided", seed=42) -> StatTestResult`
   - `ecdf_with_bands(values, alpha=0.05) -> pd.DataFrame` (`value`, `ecdf`, `dkw_lower`, `dkw_upper` via Dvoretzky–Kiefer–Wolfowitz inequality)
   - `kde_density(values, grid_points=200, bw_method="scott") -> pd.DataFrame`
   - `lowess_smooth(x, y, frac=0.3, it=3) -> pd.DataFrame` (lazy `statsmodels.nonparametric.smoothers_lowess.lowess`)
7. **Assumption-Guided Helper & Promoted Simulations**:
   - `compare_two_groups(x, y, paired=False, alpha=0.05) -> Dict[str, Any]` (runs normality + Levene checks and executes matching parametric & nonparametric tests side-by-side).
   - `simulate_one_sample_ztest(...)`, `simulate_two_sample_ttest(...)` (promoting [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb)).

---

### 3. Categorical Parametric & Non-Parametric Inference (`estatecnica.categorical`)

#### [MODIFY] [transforms.py](../../src/estatecnica/categorical/transforms.py)
- `contingency_table(df_or_x, col_a, col_b=None, dropna=True) -> pd.DataFrame`
- `collapse_rare_categories(series, min_count=None, min_fraction=None, other_label="Other") -> pd.Series`
- `proportion_table(series_or_table, normalize="index"|"columns"|"all") -> pd.DataFrame`

#### [MODIFY] [stats_tests.py](../../src/estatecnica/categorical/stats_tests.py)
- `one_sample_proportion_test(successes, n_obs, p0=0.5, alpha=0.05, method="wilson"|"exact"|"ztest", alternative="two-sided") -> StatTestResult` (Wilson score CI by default)
- `two_sample_proportion_test(success_a, n_a, success_b, n_b, alpha=0.05, method="ztest", ci_method="newcombe") -> StatTestResult`
- `chi_square_independence_test(table, correction=True, alpha=0.05) -> CategoricalTestResult` (checks Cochran rule `< 5`, returns expected counts, **standardized Pearson residuals**, **Cramér's $V$**, and **$\phi$**)
- `chi_square_goodness_of_fit(observed, expected=None, alpha=0.05) -> CategoricalTestResult`
- `fisher_exact_test(table_2x2, alpha=0.05, alternative="two-sided") -> StatTestResult` (odds ratio + exact CI)
- `mcnemar_test(table_2x2, exact=True, correction=True, alpha=0.05) -> StatTestResult`
- `cochrans_q_test(binary_matrix, alpha=0.05) -> StatTestResult`
- `odds_ratio_and_risk_ratio(table_2x2, alpha=0.05) -> Dict[str, Any]`
- `simulate_chi_square_independence(...)` & `simulate_chi_square_gof(...)` & `simulate_proportion_test(...)` (promoting [categorial_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb) & [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb)).

#### [MODIFY] [plotting.py](../../src/estatecnica/categorical/plotting.py) & [plotting.py](../../src/estatecnica/tabular/plotting.py) & `__init__.py` exports
- `tabular.plotting`: `plot_group_comparison` (boxplot/violin + jittered points), `plot_ecdf_bands`, `plot_lowess_fit`, `plot_bootstrap_distribution`.
- `categorical.plotting`: `plot_contingency_residuals` (observed vs expected / standardized residual heatmap), `plot_proportion_intervals`.
- Export public functions and dataclasses from `estatecnica.core`, `estatecnica.tabular`, and `estatecnica.categorical`.

---

### 4. Tests, Docs & Rewired Notebooks

- #### [NEW] `tests/core/test_validation_and_types.py`
- #### [NEW] `tests/categorical/test_transforms.py`, `test_stats_tests.py`, `test_plotting.py`
- #### [MODIFY] `tests/tabular/test_stats_tests.py` & `tests/tabular/test_plotting.py`
  - Verify exact numerical parity against known textbook references (Welch $t$, Mann–Whitney, Kruskal–Wallis, Dunn Holm adjustment, Friedman, Wilson/Newcombe CIs, Fisher exact, McNemar, standardized Pearson residuals, BCa bootstrap seed reproducibility, DKW ECDF bounds).
- #### [MODIFY] [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb) & [categorial_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb)
  - Rewire to import from `estatecnica.tabular` and `estatecnica.categorical` instead of inline notebook implementations, plus add a new showcase `notebooks/showcase/statistics/parametric_vs_nonparametric.ipynb`.
- #### [MODIFY] [repo-structure-spec.md](../../docs/specs/repo-structure-spec.md) & [README.md](../../README.md).

---

## Verification Plan

```bash
uv run python -m unittest discover -s tests/core -v
uv run python -m unittest discover -s tests/categorical -v
uv run python -m unittest tests.tabular.test_stats_tests -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/statistics/basic_stat_test_simulation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/statistics/parametric_vs_nonparametric.ipynb
```
