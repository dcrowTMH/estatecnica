# Parametric & Non-Parametric Statistical Methods Plan

Date: 2026-12-19
Status: Draft for review (no implementation started)
Target Domains: `estatecnica.core`, `estatecnica.tabular`, `estatecnica.categorical`

## Goal Description

Build a comprehensive, reusable **parametric and non-parametric inference** layer across `estatecnica`—populating the structural placeholders in `core/` and `categorical/`, expanding `tabular/stats_tests.py` beyond `simulate_one_sample_ttest`, and promoting the remaining exploratory simulations from [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb) and [categorial_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb) into tested library code.

Every test returns a structured result dataclass containing the test statistic, $p$-value, **effect size**, **confidence interval** (where applicable), sample sizes, and assumption diagnostics—rather than bare $p$-values or print-only output.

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

## User Review Required

> [!IMPORTANT]
> **Populating `core/` and `categorical/` Structural Placeholders**:
> Currently `src/estatecnica/core/` and `src/estatecnica/categorical/` are 1-line placeholders. Implementing shared result dataclasses (`StatTestResult`, `GroupComparisonResult`, `CategoricalTestResult`) in `core/types.py` and building `categorical/` avoids duplicating result contracts across `tabular`, `categorical`, and `experiments`.

> [!IMPORTANT]
> **Relationship with `design-of-experiment-plan.md`**:
> [design-of-experiment-plan.md](../../docs/plan/design-of-experiment-plan.md) handles the product/DOE **experimentation lifecycle** (MDE power planning, Sample Ratio Mismatch, CUPED variance reduction, group-sequential peeking bounds, $2^k$ factorial designs, and bandits). This plan provides the **core statistical inference, effect sizes, assumption diagnostics, nonparametric tests, resampling, and categorical testing primitives** that both analysts and `experiments` build upon.

> [!IMPORTANT]
> **Welch's $t$-test / Brown–Forsythe as Safe Defaults**:
> Following modern applied statistics standards, two-sample independent $t$-tests default to `equal_var=False` (Welch's $t$-test) and Levene's test defaults to `center="median"` (Brown–Forsythe), while still allowing `equal_var=True` or `center="mean"` explicitly.

---

## Open Questions

1. **Shared `core/` Adoption**: Confirm placing `StatTestResult` / validation helpers in `src/estatecnica/core/` so `tabular.stats_tests`, `categorical.stats_tests`, and future `experiments` share one result schema?
2. **Guided `compare_groups` Wrapper**: Would you like an assumption-guided helper (e.g., `compare_two_groups(x, y, paired=False, auto_select=True)`) that runs normality/variance checks and returns both the diagnostic findings and recommended test result, or keep every test strictly explicit (or provide both)?
3. **Simulation Helpers Promotion**: Confirm promoting all remaining notebook simulations (`z_test`, two-sample `t_test`, one/two-sample `proportion_test`, `chi2_independence`, `chi2_gof`) into `tabular/stats_tests.py` and `categorical/stats_tests.py` and rewiring [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb) and [categorial_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb) to import from `estatecnica`?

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
