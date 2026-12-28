# Missing Data Diagnostics, Non-Imputation & Imputation Plan

Date: 2026-12-19
Status: Prediction diagnostics, numeric and multi-categorical OLS pooling, D1 factor tests, numeric missing-outcome policies, and one-outcome delta sensitivity implemented; broader workflows remain planned
Target Domain: `estatecnica.tabular` (`missing.py`, `multiple_imputation.py`) & `estatecnica.time_series` (temporal gap helper)

## Implementation Progress

`missing_summary`, `missing_correlation`, `complete_case_report`, indicator
flags, `GroupImputer`, simple/mixed-type/iterative/scaled-KNN imputer builders,
and CV comparison are available. `fill_time_series_gaps` provides causal
forward or trailing-mean filling and explicit noncausal interpolation. Plots,
tests, and an executable missing-data notebook cover these APIs.
`pool_multiple_imputation_ols` now handles numeric predictors with missing
values and a complete numeric outcome, using repeated posterior draws and
Barnard-Rubin small-sample degrees of freedom. The outcome enters the
imputation model but is never imputed. The result exposes within, between, and
total variances and the fraction of missing information; a notebook compares
pooled with complete-case OLS. `sensitivity_multiple_imputation_ols` tests
user-specified additive shifts to originally missing cells of one numeric
predictor, reusing the same imputation draws across scenarios. A plot displays
pooled coefficient intervals against the shift. This limited post-imputation
check does not identify the missingness mechanism.
`pool_categorical_imputation_ols` covers one incomplete binary or
multicategory predictor with complete numeric covariates and a complete
outcome. `pool_mixed_imputation_ols` adds chained updates for incomplete
numeric predictors alongside that one categorical predictor. It uses
Bayesian-ridge draws for numeric columns and multinomial-logit draws for the
category, with a fixed OLS reference level. Chains now start from independent
samples of observed values and record per-cycle numeric mean/standard
deviation and category proportions for trace plots. These plots help inspect
drift and mixing but do not establish chain convergence.
`pool_multicategorical_imputation_ols` extends the chained approach to two
or more incomplete categorical columns, with optional incomplete numeric
predictors, fixed reference categories, and per-column audits. Pooled OLS
results now retain full per-imputation coefficient covariance matrices;
`test_pooled_categorical_factor` uses a D1 joint Wald approximation to test
all nonreference dummies of a factor together.
`pool_missing_outcome_ols` now supports incomplete continuous outcomes and
optionally incomplete numeric predictors, with complete numeric auxiliary
columns for imputation. Its required analysis policy either fits all
completed rows or removes originally missing-outcome rows from each OLS fit.
`sensitivity_missing_outcome_ols` now shifts only imputed continuous outcomes
across user-specified scenarios while reusing the same completed datasets;
the plot shows pooled coefficient intervals against the shift. This probes
assumptions and cannot identify the missingness mechanism.
Categorical predictors with missing outcomes, ordinal-specific imputation
models, and joint MNAR modeling remain separate work.

The repository currently uses scikit-learn 1.6.1, for which
`IterativeImputer` needs the experimental import. The builder handles this
internally and also supports newer versions with a direct import.

## Goal Description

Provide a complete, leakage-safe **missing data** toolkit in `estatecnica.tabular` (and temporal alignment helpers for `time_series`) covering:

1. **Missingness Profiling & Association Diagnostics** (identifying where data is missing and whether missingness is associated with observed columns; this cannot establish MAR or rule out MNAR).
2. **Non-Imputation & Structural Handling** (complete-case analysis impact reports, missingness indicator flags, and explicitly documenting/routing to missing-native models like `HistGradientBoosting`).
3. **Simple & Model-Based Imputation Pipelines** (mean/median/mode, group-stratified, KNN, and Iterative/MICE regression imputation—all `BaseEstimator` / `TransformerMixin` compliant for CV).
4. **Inferential Multiple Imputation (Rubin's Rules)** so regression/statistical CIs are not artificially narrowed by single deterministic imputation.
5. **Missing-Data Sensitivity Checks** to show how inferential conclusions respond to plausible shifts in missing predictor values.

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **Diagnostics & Association Tests** | Not specified | **Missingness profile table** (count, %, dtype, unique non-null), **row-completeness report**, **co-missingness correlation matrix**, and exploratory tests of whether missingness in column $j$ is associated with observed columns. Such tests may challenge MCAR but cannot distinguish MAR from MNAR. Include sensitivity analysis for inferential conclusions. |
| **Non-Imputation Workflows** | "non imputation" + mean/mode | Explicit **`complete_case_report`** (quantifying row loss & feature mean shift before/after listwise deletion), **Missingness Indicators** (`add_missing_indicators` / `MissingIndicator` — because missingness is often informative in MNAR/MAR), and **Native-NaN Model Support** (`HistGradientBoostingRegressor`/`Classifier` skip imputation cleanly). |
| **Simple & Group Imputers** | Mean / mode | **`make_simple_imputer`** (`mean`, `median`, `most_frequent`, `constant`, with optional `add_indicator=True`) plus **`GroupImputer`** (fits per-group mean/median/mode on training rows only, falling back to global statistic for unseen groups). |
| **Model-Based Imputers** | Regression imputation | **`make_knn_imputer`** (`StandardScaler` + `KNNImputer`, since unscaled Euclidean distance breaks KNN imputation!) and **`make_iterative_imputer`** (`IterativeImputer` / MICE supporting BayesianRidge, Ridge, or RandomForest estimators + stochastic `sample_posterior=True` option). |
| **Inferential Multiple Imputation** | Single regression imputation | **Rubin's Rules pooling (`pool_multiple_imputation_ols`)**: fits OLS across $m$ stochastically imputed datasets (`sample_posterior=True`) and pools within- and between-imputation variance so standard errors & $p$-values remain valid! |
| **Time-Series Missing Data** | Not specified | Explicit boundary: do **not** run cross-sectional mean/KNN imputation blindly across time series; provide causal **`fill_time_series_gaps`** (`ffill` with `limit`, causal trailing mean, or explicit non-causal interpolation warning). |
| **CV Benchmarking** | Not specified | **`compare_imputation_pipelines`** helper to benchmark non-imputation vs simple vs KNN vs MICE inside CV folds. |

---

## User Review Required

> [!WARNING]
> **Single Regression Imputation Underestimates Variance**:
> Deterministic regression imputation (`sample_posterior=False`) shrinks residual variance and artificially inflates correlation and $R^2$ for inferential statistics. Predictive pipelines should compare imputers via CV; inferential OLS workflows with substantial missingness should use `pool_multiple_imputation_ols` (Rubin's Rules).

> [!IMPORTANT]
> **Alignment with Existing `tabular` Contracts**:
> Existing [tabular/outliers.py](../../src/estatecnica/tabular/outliers.py) and [tabular/classification.py](../../src/estatecnica/tabular/classification.py) reject `NaN` inputs with `ValueError`. Putting `make_*_imputer` builders ahead of `OutlierClipper` / classifiers in a `Pipeline` enables end-to-end handling on incomplete datasets without weakening strict downstream checks.

---

## Decisions Applied in the Prediction Increment

1. `make_iterative_imputer` handles the experimental import required by the installed scikit-learn version.
2. `make_tabular_imputer` supports explicit numeric and categorical columns using `ColumnTransformer`.
3. `fill_time_series_gaps` lives in `time_series/transforms.py` and never inserts timestamps implicitly.

---

## Proposed Changes

### 1. Missing Data Diagnostics, Imputers & Rubin Pooling

#### [NEW] [missing.py](../../src/estatecnica/tabular/missing.py)
- **Profiling & Non-Imputation Diagnostics**:
  - `missing_summary(X) -> pd.DataFrame`: per-column missing count, fraction, dtype, and non-null count.
  - `missing_correlation(X) -> pd.DataFrame`: pairwise correlation of missingness indicators (identifies structural co-missingness).
  - `complete_case_report(X, y=None) -> CompleteCaseResult`: rows retained/dropped, retention rate, and standardized mean differences between complete and incomplete rows (bias check!).
  - `missingness_associations(X, target_col) -> pd.DataFrame` (implemented): tests whether `X[target_col].isna()` relates to other observed columns (Welch $t$-test / $\chi^2$, Holm-adjusted exploratory p-values); does not assign MCAR/MAR/MNAR labels. Add a separate sensitivity-analysis workflow for inferential use.
  - `add_missing_indicators(X, columns=None) -> pd.DataFrame`: appends `{col}_missing` flags without altering values.
- **Leakage-Safe Imputer Builders (`BaseEstimator` / `Pipeline`)**:
  - `make_simple_imputer(strategy="median", add_indicator=False, fill_value=None) -> SimpleImputer` (wrapping DataFrame output preservation option).
  - `GroupImputer(group_col, strategy="median", add_indicator=False)` (`BaseEstimator`, `TransformerMixin`).
  - `make_knn_imputer(n_neighbors=5, weights="distance", scale=True, add_indicator=False) -> Pipeline` (`StandardScaler` before `KNNImputer`).
  - `make_iterative_imputer(estimator=None, max_iter=10, sample_posterior=False, add_indicator=False, random_state=42) -> IterativeImputer`.
  - `make_tabular_imputer(numeric_cols, categorical_cols=(), numeric_strategy="median", categorical_strategy="most_frequent", add_indicator=False) -> ColumnTransformer`.
- **Inferential Multiple Imputation**:
  - `pool_multiple_imputation_ols(X, y, n_imputations=20, max_iter=10, random_state=42) -> PooledOlsResult` (implemented in `multiple_imputation.py`): runs `IterativeImputer(sample_posterior=True)` with distinct seeds, fits OLS per dataset, and pools estimates, total variance $T = \bar{U} + (1 + 1/m)B$, degrees of freedom (Barnard–Rubin), and FMI (Fraction of Missing Information).
  - `sensitivity_multiple_imputation_ols(X, y, column, deltas, ...) -> OlsSensitivityResult` (implemented): includes zero as the baseline, adds each delta in original predictor units to only the originally missing cells in `column`, fits OLS and pools estimates across the same imputation draws, and returns per-scenario coefficient and audit tables. Deltas require domain justification; the output does not estimate an MNAR mechanism.
  - `pool_categorical_imputation_ols(X, y, categorical_column, reference=None, ...) -> PooledCategoricalOlsResult` (implemented): fits a multinomial logit to observed category values using the complete outcome and complete numeric predictors; draws parameters from an asymptotic normal approximation, samples missing categories, uses a fixed reference level for OLS dummy terms, and pools termwise inference. Per-imputation level counts provide an audit. This does not provide a joint factor test or handle multiple incomplete columns.
  - `pool_mixed_imputation_ols(X, y, categorical_column, n_cycles=5, ...) -> PooledMixedOlsResult` (implemented): independent approximate fully conditional chains update incomplete numeric columns using Bayesian-ridge posterior predictive draws and one incomplete categorical column using multinomial-logit parameter and category draws. The complete outcome conditions both models. The result pools OLS terms and audits category counts, numeric imputed means, and per-cycle trace summaries. Visual trace inspection is available; automated convergence certification, missing outcomes, and joint factor tests remain outside this helper.
  - `pool_multicategorical_imputation_ols(X, y, categorical_columns, references=None, ...) -> PooledMultiCategoricalOlsResult` (implemented): chains two or more incomplete categorical predictors using separate multinomial-logit models that condition on the current values of other predictors and the complete outcome. Optional incomplete numeric columns use Bayesian-ridge draws. Stable reference levels, imputed category counts per column, and chain traces support audit. Sparse levels can make conditional models unidentifiable; missing outcomes remain outside this helper.
  - `pooled_ols_wald_test(result, terms)` and `test_pooled_categorical_factor(result, column)` (implemented): retain aligned full OLS coefficient covariance matrices per imputation and apply the D1 pooled multiparameter Wald approximation. The factor helper tests all nonreference dummy terms together, returning F, degrees of freedom, p-value, and relative variance increase. This is a large-sample approximation and requires positive-definite within covariance.
  - `pool_missing_outcome_ols(X, y, analysis=..., auxiliary=None, ...) -> PooledOutcomeOlsResult` (implemented): jointly imputes missing continuous outcome and numeric predictor values, optionally using complete auxiliary columns excluded from the OLS model. The caller explicitly chooses `include_imputed` for all completed rows or `observed_only` for multiple imputation then deletion. Outcome missingness, analyzed row count, and per-draw imputed-outcome summaries are audited; the choice depends on the inference goal and auxiliary information.
  - `sensitivity_missing_outcome_ols(X, y, deltas, auxiliary=None, ...) -> OutcomeSensitivityResult` (implemented): adds fixed deltas in outcome units to only originally missing outcome cells after each stochastic imputation, reuses the same draws across scenarios, and pools all-row OLS. The zero-shift scenario matches `pool_missing_outcome_ols(..., analysis="include_imputed")` with the same settings. This is an assumption check, not an MNAR estimator.

---

### 2. Plotting, Exports, Tests & Showcase

#### [MODIFY] [plotting.py](../../src/estatecnica/tabular/plotting.py)
- `plot_missing_summary(summary: pd.DataFrame, ax=None, show=True)`: bar chart of missing % per column.
- `plot_missing_matrix(X: pd.DataFrame, max_rows=200, ax=None, show=True)`: binary missingness heatmap across rows and columns.
- `plot_missing_correlation(corr: pd.DataFrame, ax=None, show=True)`: co-missingness correlation heatmap.
- `plot_ols_sensitivity(result, term, ax=None, show=True)` (implemented): pooled estimate and interval across predictor shifts, with zero-effect and zero-shift references.
- `plot_outcome_sensitivity(result, term, ax=None, show=True)` (implemented): pooled coefficient and interval across shifts to imputed continuous outcomes.
- `plot_mixed_imputation_trace(result, variable, statistic="mean", ax=None, show=True)` (implemented): per-chain cycle traces for numeric imputed mean or standard deviation and categorical imputed proportions.

#### [MODIFY] [__init__.py](../../src/estatecnica/tabular/__init__.py)
- Export `CompleteCaseResult`, `PooledOlsResult`, `missing_summary`, `missing_correlation`, `complete_case_report`, `missingness_associations` (implemented), `add_missing_indicators`, `GroupImputer`, `make_simple_imputer`, `make_knn_imputer`, `make_iterative_imputer`, `make_tabular_imputer`, `pool_multiple_imputation_ols`.

#### [NEW] Tests, Docs & Showcase
- #### [NEW] [test_missing.py](../../tests/tabular/test_missing.py): association detection without mechanism labeling, complete-case bias check, `GroupImputer` unseen-group fallback, `KNNImputer` scaling inside CV folds (no leakage), `IterativeImputer` convergence, and Rubin's Rules calculations on synthetic data.
- #### [MODIFY] [test_plotting.py](../../tests/tabular/test_plotting.py).
- #### [NEW] [missing_data_workflow.ipynb](../../notebooks/showcase/tabular/missing_data_workflow.ipynb).
- #### [MODIFY] [tabular-modeling-spec.md](../../docs/specs/tabular-modeling-spec.md).

---

## Verification Plan

```bash
uv run python -m unittest tests.tabular.test_missing -v
uv run python -m unittest tests.tabular.test_multiple_imputation -v
uv run python -m unittest tests.tabular.test_pooled_tests -v
uv run python -m unittest tests.tabular.test_missing_outcome -v
uv run python -m unittest tests.tabular.test_plotting -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/missing_data_workflow.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/missing_data_sensitivity.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/categorical_imputation_ols.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/mixed_imputation_ols.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/multicategorical_imputation_ols.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/missing_outcome_ols.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/missing_outcome_sensitivity.ipynb
```
