# Advanced Regression & Nonlinear Supervised Models Plan

Date: 2026-12-19
Status: Tree and ensemble builders, focused GLM inference, and NB2 count inference implemented; broader diagnostics remain planned
Target Domain: `estatecnica.tabular`

## Implemented Increment (2026-12-20)

Decision tree, random forest, and histogram gradient boosting pipelines are
available for regression and classification in `tabular/ensembles.py`. Tree
builders expose `ccp_alpha` and `max_depth`; `tree_depth_scores` compares
candidate depths within CV folds. `plot_tree_depth_scores` and the showcase
notebook cover training/validation/test comparisons. The existing grouped
permutation importance helper supports interpretation on validation rows.
Histogram boosting accepts numeric NaNs without a separate imputer.
Pruning-path search, partial dependence, and quantile models remain planned.

## GLM Inference Increment (2026-12-20)

`tabular/glm.py` adds binary 0/1 logit summaries, log-linked Poisson counts
with exposure or offset, and log-linked Gamma summaries for positive outcomes.
Coefficient intervals may use classical or HC0/HC1/HC3 covariance. Exponentiated
intervals, a Poisson Pearson dispersion screening flag, a coefficient plot,
tests, and a notebook are included. This increment does not auto-select a
family from a diagnostic p-value. Multiclass logit, calibration plots, and
richer GLM diagnostics remain open.

## Negative Binomial Increment (2026-12-21)

`fit_negative_binomial_summary` uses the discrete NB2 likelihood to estimate
the dispersion parameter rather than fixing it in a GLM family. It accepts
the same count, exposure, offset, and full-rank numeric input contract as the
Poisson summary. The result keeps the dispersion estimate separate from the
mean-model incidence-rate ratios, reports coefficient intervals and AIC, and
supports classical or HC0/HC1/HC3 covariance. `predict_count_mean` scores
new rows using their explicitly supplied exposure or offset. Tests cover known synthetic
effects, exposure-offset equivalence, and a Poisson comparison on identical
rows. A notebook demonstrates the two fits. The dispersion flag remains a
screening heuristic, not an automatic model-selection rule.

## Goal Description

Extend `estatecnica.tabular` with **advanced regression and nonlinear tree/ensemble models**—covering inferential & generalized linear models (logistic/logit inference, Poisson/Gamma/count GLMs), regression & classification trees with pruning, random forests, gradient boosting, and distribution-free prediction intervals—while integrating cleanly with existing [classification.py](../../src/estatecnica/tabular/classification.py) (which already provides predictive `make_logistic_classifier`).

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **Logistic Regression** | Logistic regression | `make_logistic_classifier` already exists for prediction. **Missing**: inferential **`fit_logit_summary`** (`statsmodels.Logit` / `MNLogit` returning **odds ratios**, Wald $z$-stats, $p$-values, confidence intervals, McFadden pseudo-$R^2$, and **Hosmer–Lemeshow / calibration diagnostics**). |
| **Generalized Linear and Count Models** | Not specified | Poisson and Gamma through `statsmodels.GLM`, plus discrete NB2 with estimated dispersion, for counts/rates (with exposure offset) and positive skewed cost/duration targets. Pearson $\chi^2 / \text{df}$ is a Poisson screening diagnostic. |
| **Regression & Classification Trees** | Regression tree | `make_tree_regressor` & `make_tree_classifier` with **cost-complexity pruning (`ccp_alpha`)** and `tree_pruning_scores` / `tree_depth_scores` CV curves (avoiding deeply overfitted unpruned trees) + interpretable text/rule extraction (`export_text`). |
| **Random Forests** | Random forest | `make_random_forest_regressor` & `make_random_forest_classifier` with **`oob_score=True`** support, `max_features` / `min_samples_leaf` control, and **Permutation Importance** (avoiding MDI high-cardinality bias!). |
| **Gradient Boosting (Modern Benchmark)** | Not specified | **`make_gbdt_regressor` & `make_gbdt_classifier`** wrapping `HistGradientBoostingRegressor`/`Classifier` (the industry standard for structured tabular performance, supporting native missing values, monotonic constraints, and early stopping). |
| **Uncertainty & Explainability** | Not specified | **Quantile Regression** (`QuantReg` / quantile GBDT) + **Split Conformal Prediction Intervals** (`conformal_regression_intervals`: finite-sample *marginal* coverage for a model fitted separately from calibration data, when calibration and future observations are exchangeable), plus **Partial Dependence (PDP)** & **ICE** diagnostics. |

---

## User Review Required

> [!IMPORTANT]
> **Avoid Duplicating Existing `make_logistic_classifier`**:
> [classification.py](../../src/estatecnica/tabular/classification.py) already exports `make_logistic_classifier`. This plan keeps predictive logistic regression there (optionally adding `penalty` / `l1_ratio` support later) and adds **inferential** `fit_logit_summary` + `fit_glm_summary` alongside tree/ensemble builders.

> [!IMPORTANT]
> **Conformal Calibration Contract**:
> The fitted model cannot use calibration or test rows. The absolute-residual threshold is the `ceil((n_cal + 1) * (1 - alpha))` order statistic of calibration errors. If that rank exceeds `n_cal`, finite intervals are unavailable at the requested alpha. Coverage is marginal under exchangeability, not a guarantee for every small test batch or under distribution shift. The standalone helper is implemented in `tabular/uncertainty.py`; further regression model builders remain planned.

> [!IMPORTANT]
> **Scaling Behavior for Tree Models**:
> Decision trees, Random Forests, and Histogram Gradient Boosting are scale-invariant. Unlike `make_svm_classifier` and `make_knn_classifier`, tree/forest builders should default to `scale=False` (still returning a `Pipeline` for uniform step compatibility with `OutlierClipper` or imputers).

---

## Open Questions

1. **Module Organization**: Put tree/forest/GBDT regressors in `src/estatecnica/tabular/regression.py` (alongside `basic-regression-plan.md`), tree/forest classifiers in `classification.py`, and GLMs in `regression.py`—or create a dedicated `src/estatecnica/tabular/ensembles.py` + `glm.py`?
2. **Conformal Intervals**: Should split conformal prediction (`ConformalRegressor` / `conformal_regression_intervals`) be included in Phase 1 alongside quantile regression, or in Phase 2?
3. **Hyperparameter Search Curves**: Mirror `knn_neighbor_scores` with `tree_depth_scores` and `forest_size_scores` (or `ccp_alpha_scores`), or rely primarily on `GridSearchCV` as shown in `classification_evaluation.ipynb`?

---

## Proposed Changes

### 1. Inferential Logit & GLMs

#### [NEW] [glm.py](../../src/estatecnica/tabular/glm.py) (or inside `regression.py`)
- `GlmSummaryResult` dataclass: `family`, `link`, `coefficients` DataFrame (`term`, `estimate`, `exp_estimate` [odds ratio / IRR], `std_error`, `z_stat`, `p_value`, `ci_lower`, `ci_upper`, `exp_ci_lower`, `exp_ci_upper`), `deviance`, `pearson_chi2`, `dispersion_ratio`, `pseudo_r2`, `aic`, `bic`, `n_obs`.
- `fit_logit_summary(X, y, add_intercept=True, cov_type="nonrobust", alpha=0.05) -> GlmSummaryResult`
- `fit_glm_summary(X, y, family="poisson"|"gamma"|"binomial"|"gaussian", link=None, offset=None, add_intercept=True, cov_type="HC3", alpha=0.05) -> GlmSummaryResult` (flags overdispersion when Poisson `dispersion_ratio > 1.5`).

---

### 2. Tree, Random Forest, Gradient Boosting & Quantile Builders

#### [MODIFY] [regression.py](../../src/estatecnica/tabular/regression.py) & [classification.py](../../src/estatecnica/tabular/classification.py)
- **Tree & Ensemble Builders**:
  - `make_decision_tree_regressor(max_depth=None, min_samples_leaf=5, ccp_alpha=0.0, random_state=42, scale=False) -> Pipeline`
  - `make_decision_tree_classifier(max_depth=None, min_samples_leaf=5, ccp_alpha=0.0, class_weight=None, random_state=42, scale=False) -> Pipeline`
  - `make_random_forest_regressor(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features="sqrt", oob_score=True, random_state=42, scale=False) -> Pipeline`
  - `make_random_forest_classifier(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features="sqrt", class_weight=None, oob_score=True, random_state=42, scale=False) -> Pipeline`
  - `make_hist_gbdt_regressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, loss="squared_error", quantile=None, random_state=42) -> Pipeline`
  - `make_hist_gbdt_classifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, class_weight=None, random_state=42) -> Pipeline`
- **Pruning, Selection & Uncertainty Helpers** (in `analysis.py`):
  - `tree_depth_scores(X, y, depths, task="regression"|"classification", cv=5, scoring=None) -> pd.DataFrame`
  - `tree_pruning_scores(X, y, ccp_alphas=None, task="regression"|"classification", cv=5) -> pd.DataFrame`
  - `conformal_regression_intervals(fitted_model, X_cal, y_cal, X_test, alpha=0.1) -> pd.DataFrame` (`prediction`, `lower`, `upper`, `width`; implemented as a standalone helper with the calibration contract above).
  - `partial_dependence_table(fitted_model, X, feature, grid_resolution=25) -> pd.DataFrame`.

---

### 3. Plotting, Exports, Tests & Showcase

#### [MODIFY] [plotting.py](../../src/estatecnica/tabular/plotting.py)
- `plot_tree_depth_scores(scores, ax=None, show=True)`
- `plot_partial_dependence(pdp_df, ax=None, show=True)`
- `plot_prediction_intervals(y_true, intervals_df, ax=None, show=True)`

#### [MODIFY] [__init__.py](../../src/estatecnica/tabular/__init__.py)
- Export `GlmSummaryResult`, `fit_logit_summary`, `fit_glm_summary`, `make_decision_tree_*`, `make_random_forest_*`, `make_hist_gbdt_*`, `tree_depth_scores`, `tree_pruning_scores`, `conformal_regression_intervals`, `partial_dependence_table`.

#### [NEW] Tests & Showcase
- #### [NEW] [test_advanced_regression.py](../../tests/tabular/test_advanced_regression.py): odds-ratio & Poisson IRR recovery on synthetic DGP, overdispersion warning, `ccp_alpha` pruning reducing overfitting, Random Forest OOB vs test consistency, HistGBDT native `NaN` handling, exact conformal quantile and repeated-simulation coverage checks (not a per-run coverage lower bound).
- #### [NEW] [advanced_regression_trees.ipynb](../../notebooks/showcase/tabular/advanced_regression_trees.ipynb).
- #### [MODIFY] [tabular-modeling-spec.md](../../docs/specs/tabular-modeling-spec.md).

---

## Verification Plan

```bash
uv run python -m unittest tests.tabular.test_advanced_regression -v
uv run python -m unittest tests.tabular.test_plotting -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/advanced_regression_trees.ipynb
```
