# Basic Regression Implementation Plan

Date: 2026-12-19
Status: Focused helpers implemented; broader plan remains draft
Target Domain: `estatecnica.tabular` (extending regression alongside existing classification/clustering)

## Goal Description

Add a clean, dual-purpose **linear regression** capability to `estatecnica.tabular` supporting both:

1. **Exploratory / Inferential Modeling** — understanding predictor relationships, hypothesis testing on coefficients, confidence intervals, collinearity checks, and classical assumption diagnostics.
2. **Predictive Modeling** — leakage-safe `scikit-learn` pipeline builders (`make_linear_regression`), cross-validation, validation-set comparison, and held-out regression evaluation aligned with existing `tabular` classifiers.

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **OLS Fitting** | Basic linear regression | Separate **inferential** (`fit_ols_summary` via `statsmodels.OLS`) and **predictive** (`make_linear_regression` pipeline) paths. |
| **Uncertainty & Inference** | Coefficient estimates | Standard errors, $t$-statistics, $p$-values, confidence intervals, $R^2$, Adjusted $R^2$, $F$-test, AIC/BIC. |
| **Robust Standard Errors** | Homoskedastic OLS only | **Heteroskedasticity-consistent SEs (`HC0`/`HC1`/`HC3`)** and **Newey–West HAC** via `get_robustcov_results` (industry default in econometrics/product analytics). |
| **Collinearity Diagnostics** | Not specified | **Variance Inflation Factor (VIF)** and condition number (`variance_inflation_factor`). |
| **Influential Points & Outliers** | Not specified | **Leverage (hat values)**, **Cook's distance**, **studentized residuals**, and **DFFITS** (complementing existing `tabular.outliers`). |
| **Assumption Tests** | Not specified | **Breusch–Pagan / White** heteroskedasticity test, **Jarque–Bera / Shapiro** residual normality, **Durbin–Watson** residual autocorrelation. |
| **Evaluation & CV** | Basic prediction | `regression_metrics` (`RMSE`, `MAE`, `R²`, `Adjusted R²`, `MAPE`, `sMAPE`), `cross_validate_regressor`, `compare_regressors`, plus diagnostic plots (`residuals vs fitted`, `scale-location`, `Cook's distance`). |

---

## User Review Required

> [!IMPORTANT]
> **Package Placement (`tabular` vs. New `regression` Domain)**:
> [research.md](../../docs/research.md) mentions a potential future `regression/` domain, while [repo-structure-spec.md](../../docs/specs/repo-structure-spec.md) keeps modeling under `tabular/` for now. This plan proposes placing basic regression inside `estatecnica.tabular` (`regression.py` + `analysis.py`/`validation.py`/`plotting.py`) so it shares `OutlierClipper`, splits, and plotting directly; it can be re-exported if a top-level `regression` domain is ever split out.

> [!IMPORTANT]
> **Predictive vs. Inferential Scaling**:
> `make_linear_regression(scale=True)` standardizes features inside a `Pipeline` for numeric conditioning and pipeline consistency, whereas `fit_ols_summary(..., standardize=False)` preserves original predictor units by default so slope interpretations ("+1 unit in X changes Y by $\hat{\beta}$") stay intact.

---

## Open Questions

1. **Module Location**: Put basic regression in `src/estatecnica/tabular/regression.py` (alongside `classification.py` and `clustering.py`), or start a new `src/estatecnica/regression/` package?
2. **Default Robust Covariance**: Should `fit_ols_summary` use classical OLS SEs by default with `cov_type="nonrobust" | "HC3" | "HAC"`, or default directly to `"HC3"` (recommended in modern applied econometrics)?
3. **Categorical Predictors**: Should Phase 1 require complete finite numeric features (matching `tabular-modeling-spec.md`), leaving dummy encoding to `advanced-data-preparation-plan.md`, or accept pandas `category`/`object` columns via optional encoding?

---

## Proposed Changes

### 1. Core Regression & Diagnostics Module

#### [NEW] [regression.py](../../src/estatecnica/tabular/regression.py)
- **Predictive Pipeline Builder** (mirrors `make_logistic_classifier`):
  - `make_linear_regression(fit_intercept: bool = True, scale: bool = True) -> Pipeline`
- **Inferential OLS Summary & Diagnostics**:
  - `OlsSummaryResult` dataclass: `coefficients` DataFrame (`term`, `estimate`, `std_error`, `t_stat`, `p_value`, `ci_lower`, `ci_upper`, `vif`), `r_squared`, `adj_r_squared`, `f_statistic`, `f_pvalue`, `aic`, `bic`, `residual_std_error`, `cov_type`, `n_obs`, `df_resid`, `fitted`, `residuals`.
  - `fit_ols_summary(X, y, add_intercept=True, cov_type="nonrobust", cov_kwds=None, alpha=0.05, compute_vif=True) -> OlsSummaryResult`
  - `ols_influence_diagnostics(X, y, add_intercept=True) -> pd.DataFrame` (`leverage`, `studentized_residual`, `cooks_distance`, `dffits`, `high_leverage_flag`, `influential_flag` using standard $4/n$ and $2p/n$ rules of thumb).
  - `ols_assumption_tests(X, y, add_intercept=True) -> Dict[str, Any]` (Breusch–Pagan test, Shapiro/Jarque–Bera normality, Durbin–Watson, condition number).

---

### 2. Regression Validation, Metrics & Plotting

#### [MODIFY] [validation.py](../../src/estatecnica/tabular/validation.py)
- Add `RegressionSplit(NamedTuple)` & `split_regression_data(X, y, test_size=0.2, validation_size=None, random_state=42)` (supports optional quantile stratification for skewed continuous targets).
- Add `cross_validate_regressor(model, X, y, cv=5, scoring=None, groups=None, random_state=42) -> pd.DataFrame`.
- Add `compare_regressors_on_validation(models, X_train, y_train, X_validation, y_validation) -> pd.DataFrame`.

#### [MODIFY] [analysis.py](../../src/estatecnica/tabular/analysis.py)
- Add `regression_metrics(y_true, y_pred, n_features=None) -> Dict[str, float]` (`rmse`, `mae`, `r2`, `adj_r2`, `mape`, `smape`, `max_error`).
- Add `compare_regressors(models, X, y, cv=5, scoring=None, groups=None) -> pd.DataFrame` (reports failed fits cleanly via `status="failed"`).

#### [MODIFY] [plotting.py](../../src/estatecnica/tabular/plotting.py)
- `plot_regression_diagnostics(fitted, residuals, leverage=None, cooks_distance=None, axes=None, show=True)`: 2×2 diagnostic grid (Residuals vs Fitted, Normal Q–Q, Scale–Location, Residuals vs Leverage / Cook's contours).
- `plot_predicted_vs_actual(y_true, y_pred, ax=None, show=True)`: scatter with 45° identity line.
- `plot_coefficient_intervals(summary: OlsSummaryResult, exclude_intercept=True, ax=None, show=True)`: forest plot of parameter estimates & confidence intervals.

#### [MODIFY] [__init__.py](../../src/estatecnica/tabular/__init__.py)
- Export `OlsSummaryResult`, `RegressionSplit`, `make_linear_regression`, `fit_ols_summary`, `ols_influence_diagnostics`, `ols_assumption_tests`, `regression_metrics`, `split_regression_data`, `cross_validate_regressor`, `compare_regressors`, `compare_regressors_on_validation`.

---

### 3. Tests, Docs & Showcase Notebook

- #### [NEW] [test_regression.py](../../tests/tabular/test_regression.py): exact coefficient recovery on noiseless synthetic linear data, HC3 vs nonrobust SE behavior under heteroskedastic errors, high-VIF collinearity detection, Cook's distance flagging a planted high-leverage outlier, `make_linear_regression` scaling inside CV folds, and metric calculations.
- #### [MODIFY] [test_plotting.py](../../tests/tabular/test_plotting.py): diagnostic grid, predicted-vs-actual, and coefficient forest plots.
- #### [NEW] [basic_regression.ipynb](../../notebooks/showcase/tabular/basic_regression.ipynb): exploratory OLS inference (VIF, HC3 SEs, Cook's distance) + predictive train/val/test evaluation.
- #### [MODIFY] [tabular-modeling-spec.md](../../docs/specs/tabular-modeling-spec.md).

---

## Verification Plan

Implementation status (2026-12-20): Core regression inference, prediction,
validation, plotting, tests, specification, and notebook are implemented.
The initial increment uses random independent-row splitting without automatic
target quantile stratification; callers should choose an explicit splitter
when continuous-target balance or row order matters. Breusch–Pagan and
Jarque–Bera are included; White and Shapiro remain optional extensions.


```bash
uv run python -m unittest tests.tabular.test_regression -v
uv run python -m unittest tests.tabular.test_plotting -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/basic_regression.ipynb
```
