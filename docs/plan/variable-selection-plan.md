# Variable Selection & Regularization Implementation Plan

Date: 2026-12-19
Status: Regularized regression and path tuning implemented; broader selection plan remains draft
Target Domain: `estatecnica.tabular`

## Implemented Increment (2026-12-20)

Ridge, Lasso, and Elastic Net pipeline builders default to scaling inside
each fit. `regularization_path_scores` reports training-fold RMSE, validation
fold RMSE, coefficients fitted on the supplied training rows, the minimum-RMSE
penalty, and the largest penalty within one standard error of that minimum.
`plot_regularization_path` shows the CV errors and coefficient trajectories.
The showcase compares tuned candidates with OLS on a separate validation set
and evaluates the selected model on untouched test rows. Stepwise selection,
CV estimator wrappers, classification regularization, stability selection,
and post-selection inference remain separate planned work.

## Goal Description

Add reusable **feature selection and shrinkage/regularization** workflows to `estatecnica.tabular`, covering classical subset selection (forward, backward, stepwise), regularized linear/logistic models (Ridge, Lasso, ElasticNet) for bias–variance control, and modern cross-validated selection diagnostics—aligned with `scikit-learn` pipelines and `tabular`'s leakage-free validation contract.

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **Subset Selection** | Forward, backward, stepwise | Both **CV-based sequential selection** (`SequentialFeatureSelector` for prediction) and **Information-Criterion stepwise** (`AIC`/`BIC`/Adjusted $R^2$ / Mallows' $C_p$ for linear models), with explicit warning against **post-selection inference bias** ($p$-values computed on the same data used for stepwise selection are anti-conservative!). |
| **Regularization & Shrinkage** | Lasso ($L_1$), Ridge ($L_2$) | Add **ElasticNet** ($L_1 + L_2$, essential when predictors are correlated because pure Lasso arbitrarily drops grouped features), plus **CV-tuned variants (`RidgeCV`, `LassoCV`, `ElasticNetCV`)** and regularized logistic regression (`LogisticRegression(penalty=..., solver="saga")` / `LogisticRegressionCV`). |
| **Bias–Variance & Path Diagnostics** | Mentioned conceptually | **Regularization path table & plot** ($\alpha$ vs coefficients and CV validation score with **1-SE rule** selection, standard in `glmnet` / Hastie-Tibshirani workflows). |
| **Tree/Model-Agnostic Selection** | Not specified | **`RFECV`** (Recursive Feature Elimination with CV) and **Permutation Importance** on out-of-fold / validation rows (avoids impurity bias of correlated features). |
| **Selection Stability** | Not specified | **Bootstrap Stability Selection** (Meinshausen & Bühlmann 2010): reports selection frequency across resamples so fragile vs robust predictors are distinguishable. |
| **Pipeline Integration** | Not specified | Every selector/regularized estimator works inside a `Pipeline` so scaling and feature selection happen **inside each CV fold** (never leaking test/validation labels during selection). |

---

## User Review Required

> [!WARNING]
> **Post-Selection Inference Hazard**:
> Running forward/backward/stepwise selection and then reporting standard OLS $p$-values on the same dataset invalidates $p$-values and confidence intervals. Our API and showcase notebook will explicitly enforce **split-sample** or **nested-CV** evaluation for selected feature sets.

> [!IMPORTANT]
> **Mandatory Feature Scaling for Shrinkage**:
> Ridge, Lasso, and ElasticNet penalize coefficient magnitudes equally; unscaled features distort regularization. All `make_ridge_*`, `make_lasso_*`, and `make_elasticnet_*` builders will default to `StandardScaler` inside the pipeline (`scale=True`).

---

## Open Questions

1. **Stepwise Criterion Default**: For `stepwise_ols_selection(...)`, should the default stopping criterion be `"bic"` (more parsimonious, preferred in analytics) or `"aic"`, alongside `"p_value"` (explicitly marked exploratory)?
2. **Task Coverage**: Should regularized builders cover **both regression and classification** (`make_lasso_regressor`, `make_ridge_regressor`, `make_elasticnet_regressor`, plus L1/ElasticNet `make_logistic_classifier` extensions) in Phase 1?
3. **1-SE Rule**: For `LassoCV` / `RidgeCV` / `ElasticNetCV` path summaries, should we expose both `alpha_min_mse` and `alpha_1se` (most regularized model within 1 standard error of best CV score)?

---

## Proposed Changes

### 1. Feature Selection & Regularization Module

#### [NEW] [feature_selection.py](../../src/estatecnica/tabular/feature_selection.py)
- **Regularized Pipeline Builders**:
  - `make_ridge_regressor(alpha=1.0, scale=True) -> Pipeline`
  - `make_lasso_regressor(alpha=1.0, scale=True, max_iter=5000) -> Pipeline`
  - `make_elasticnet_regressor(alpha=1.0, l1_ratio=0.5, scale=True, max_iter=5000) -> Pipeline`
  - `make_ridge_cv_regressor(alphas=None, cv=5, scale=True) -> Pipeline`
  - `make_lasso_cv_regressor(alphas=None, cv=5, scale=True, max_iter=5000) -> Pipeline`
  - `make_elasticnet_cv_regressor(l1_ratio=(0.1, 0.5, 0.9), cv=5, scale=True, max_iter=5000) -> Pipeline`
- **Subset & Stepwise Selection**:
  - `StepwiseResult` dataclass: `selected_features`, `direction`, `criterion`, `history: pd.DataFrame` (`step`, `action`, `feature`, `criterion_value`, `adj_r2`, `n_features`).
  - `stepwise_ols_selection(X, y, direction="both", criterion="bic", p_enter=0.05, p_remove=0.10, max_features=None) -> StepwiseResult` (`direction` in `"forward"`, `"backward"`, `"both"`).
  - `make_sequential_selector_pipeline(estimator, n_features_to_select="auto", direction="forward", cv=5, scoring=None, scale=True) -> Pipeline` (wraps `SequentialFeatureSelector`).
  - `make_rfecv_pipeline(estimator, step=1, min_features_to_select=1, cv=5, scoring=None, scale=True) -> Pipeline` (wraps `RFECV`).
- **Path, Importance & Stability Diagnostics**:
  - `regularization_path_scores(X, y, model="lasso", alphas=None, l1_ratio=0.5, cv=5, scoring="neg_root_mean_squared_error") -> RegularizationPathResult`: returns `scores` DataFrame (`alpha`, `train_mean`, `validation_mean`, `validation_std`, `n_nonzero`), `coefficients` DataFrame, `best_alpha`, `alpha_1se`.
  - `stability_selection(X, y, alpha=None, n_resamples=50, sample_fraction=0.75, threshold=0.6, random_state=42) -> pd.DataFrame` (bootstrap selection probabilities per feature).
  - `permutation_importance_table(fitted_model, X, y, scoring=None, n_repeats=10, random_state=42) -> pd.DataFrame`.

---

### 2. Plotting & Exports

#### [MODIFY] [plotting.py](../../src/estatecnica/tabular/plotting.py)
- `plot_regularization_path(path_result: RegularizationPathResult, axes=None, show=True)`: dual panel showing CV score vs $\log(\alpha)$ (marking `best_alpha` & `alpha_1se`) and coefficient trajectories vs $\log(\alpha)$.
- `plot_selection_history(result: StepwiseResult, ax=None, show=True)`: criterion value across forward/backward/stepwise steps.
- `plot_feature_importance(importance_df: pd.DataFrame, top_n=15, ax=None, show=True)`: horizontal error-bar plot for permutation importance or stability scores.

#### [MODIFY] [__init__.py](../../src/estatecnica/tabular/__init__.py)
- Export `StepwiseResult`, `RegularizationPathResult`, `make_*` regularized/selector builders, `stepwise_ols_selection`, `regularization_path_scores`, `stability_selection`, `permutation_importance_table`.

---

### 3. Tests, Docs & Showcase Notebook

- #### [NEW] [test_feature_selection.py](../../tests/tabular/test_feature_selection.py): recover true sparse support on synthetic sparse data with noise distractors; compare Ridge vs Lasso vs ElasticNet on correlated predictors; verify `SequentialFeatureSelector` pipeline fits inside CV without leakage; verify `alpha_1se >= best_alpha`; verify `stepwise_ols_selection` forward/backward/both behavior.
- #### [MODIFY] [test_plotting.py](../../tests/tabular/test_plotting.py).
- #### [NEW] [variable_selection_regularization.ipynb](../../notebooks/showcase/tabular/variable_selection_regularization.ipynb).
- #### [MODIFY] [tabular-modeling-spec.md](../../docs/specs/tabular-modeling-spec.md).

---

## Verification Plan

```bash
uv run python -m unittest tests.tabular.test_feature_selection -v
uv run python -m unittest tests.tabular.test_plotting -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/variable_selection_regularization.ipynb
```
