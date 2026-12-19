# Advanced Data Preparation Implementation Plan

Date: 2026-12-19
Status: Focused helpers implemented; broader plan remains draft
Target Domain: `estatecnica.tabular` (`transforms.py` — currently a 1-line placeholder) & `estatecnica.time_series`

## Goal Description

Build out `src/estatecnica/tabular/transforms.py` (currently empty) and complementary preprocessing helpers covering **Box–Cox transformations, PCA, and detrending**, along with the surrounding industrial-standard feature engineering and diagnostic utilities needed for safe, reproducible ML and statistical pipelines.

Every learned transformer follows the `scikit-learn` `BaseEstimator` + `TransformerMixin` contract (matching [OutlierClipper](../../src/estatecnica/tabular/outliers.py#L105-L136)), fitting strictly on training rows inside cross-validation pipelines.

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **Power / Skewness Transforms** | `BoxCoxTrans` | **Box–Cox** (`x > 0` enforced) **+ Yeo–Johnson** (`PowerTransformer(method="yeo-johnson")`, works on zero/negative values), **`Log1pTransformer`**, **`QuantileTransformer`** (Gaussian/uniform rank mapping), and pre-transform **`skewness_report`** diagnosing which columns exceed `|skew| > 0.75`. |
| **PCA** | `PCA` | `make_pca_pipeline` (`StandardScaler` + `PCA`, supporting `n_components` as int or variance threshold like `0.95`), plus **`pca_diagnostics`** returning explained variance ratio, cumulative variance, **loadings matrix**, **Hotelling's $T^2$**, and **Q-residual (SPE) reconstruction error** (standard industrial process monitoring / outlier diagnostics), plus **`TruncatedSVD`** for sparse/uncentered inputs. |
| **Detrending** | `Detrend` | Explicit separation of: (1) **Leakage-safe `TrendDetrender`** (`BaseEstimator`/`TransformerMixin` fitting linear/polynomial trend on training index/time column only), (2) **First/seasonal differencing** (`time_series.transforms.difference_series`), and (3) **Signal / HP / rolling detrending** (`scipy.signal.detrend` / `hpfilter` for exploratory non-predictive work). |
| **Mixed-Type & Nonlinear Prep** | Not specified | **Column-type pipeline builders** (`make_tabular_preprocessor` wrapping `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")`, `OrdinalEncoder`, `RobustScaler`, `SplineTransformer`, `PolynomialFeatures`), plus **feature name preservation** (`get_feature_names_out`). |
| **Data Leakage Prevention** | Not specified | Strict rule: never fit Box–Cox $\lambda$, scalers, PCA rotations, or polynomial trends across combined train+test data; provide pipeline builders so CV folds re-fit every step. |

---

## User Review Required

> [!IMPORTANT]
> **Box–Cox Positivity Constraint**:
> Box–Cox strictly requires strictly positive values ($x > 0$). Rather than silently adding an arbitrary shift inside `BoxCox`, the helper will raise `ValueError` on non-positive columns and explicitly recommend `method="yeo-johnson"` or an explicit `shift` parameter when zeros/negatives exist.

> [!IMPORTANT]
> **DataFrame Index & Column Name Preservation**:
> Custom transformers and wrappers should preserve pandas `DataFrame` indices and expose meaningful `get_feature_names_out()` names (e.g., `PC1`, `PC2`, `spline_*`), matching `OutlierClipper`.

---

## Open Questions

1. **PCA Scaling Default**: Should `make_pca_pipeline` standardize features (`StandardScaler()`) by default (`scale=True`), since unscaled PCA is dominated by high-variance units?
2. **Mixed-Type Inputs**: Should `tabular/transforms.py` add `ColumnTransformer`-based mixed numeric+categorical preprocessing (`make_tabular_preprocessor`) in Phase 1, or keep Phase 1 numeric-only and add categorical encoding together with the `categorical` domain?
3. **Detrending Scope**: Confirm keeping sequential/calendar time-series detrending (`difference_series`, STL/HP trend removal) in `time_series/transforms.py` while keeping fitted `PolynomialTrendDetrender` (over a numeric time/order feature) in `tabular/transforms.py`?

---

## Proposed Changes

### 1. Tabular Feature Transforms & Diagnostics

#### [MODIFY] [transforms.py](../../src/estatecnica/tabular/transforms.py)
- **Diagnostics**:
  - `skewness_report(X) -> pd.DataFrame`: per-column skewness, kurtosis, min/max, positivity check, and recommended transform (`none`, `log1p`, `box-cox`, `yeo-johnson`).
- **Power & Scale Transformers (`BaseEstimator`, `TransformerMixin`)**:
  - `make_power_transformer(method="yeo-johnson", standardize=True) -> Pipeline` (wraps `PowerTransformer`, guarding `method="box-cox"` positivity with clear errors).
  - `make_robust_scaler() -> Pipeline` / `make_quantile_transformer(...)`.
  - `Log1pTransformer(offset=0.0)` (reversible via `inverse_transform`).
- **Dimensionality Reduction & Diagnostics**:
  - `make_pca_pipeline(n_components=0.95, scale=True, whiten=False, random_state=42) -> Pipeline`
  - `pca_summary(pipeline, X) -> PCASummaryResult`: dataclass containing `explained_variance_ratio`, `cumulative_variance`, `loadings: pd.DataFrame`, `scores: pd.DataFrame`, `hotelling_t2`, `reconstruction_error`.
- **Detrending & Nonlinear Basis Builders**:
  - `TrendDetrender(degree=1, time_col=None, value_cols=None)` (implemented): sklearn-compatible transformer using an explicit numeric time column or DatetimeIndex, retaining the training origin across future chunks; supports `inverse_transform`.
  - `make_spline_features(n_knots=5, degree=3, include_bias=False)` & `make_polynomial_features(degree=2, include_bias=False, interaction_only=False)`.
  - `make_tabular_preprocessor(numeric_features, categorical_features=(), numeric_scaler="standard", power_transform=None) -> ColumnTransformer`.

---

### 2. Plotting & Public Exports

#### [MODIFY] [plotting.py](../../src/estatecnica/tabular/plotting.py)
- `plot_pca_variance(summary: PCASummaryResult, ax=None, show=True)`: scree bars + cumulative variance curve with 80%/90%/95% reference lines.
- `plot_pca_biplot(summary: PCASummaryResult, pc_x=1, pc_y=2, labels=None, top_loadings=5, ax=None, show=True)`.
- `plot_transform_comparison(values, method="yeo-johnson", axes=None, show=True)`: before/after histogram + normal Q–Q grid.

#### [MODIFY] [__init__.py](../../src/estatecnica/tabular/__init__.py)
- Export `PCASummaryResult`, `Log1pTransformer`, `TrendDetrender`, `skewness_report`, `make_power_transformer`, `make_pca_pipeline`, `pca_summary`, `make_spline_features`, `make_polynomial_features`, `make_tabular_preprocessor`.

---

### 3. Tests, Docs & Showcase Notebook

- #### [NEW] [test_transforms.py](../../tests/tabular/test_transforms.py): Box–Cox positivity rejection, Yeo–Johnson skewness reduction, `inverse_transform` round-trips, PCA explained variance & loadings recovery, `TrendDetrender` leakage-free fit on train-only, `ColumnTransformer` unseen-category safety.
- #### [MODIFY] [test_plotting.py](../../tests/tabular/test_plotting.py).
- #### [NEW] [data_preparation_pca.ipynb](../../notebooks/showcase/tabular/data_preparation_pca.ipynb).
- #### [MODIFY] [tabular-modeling-spec.md](../../docs/specs/tabular-modeling-spec.md).

---

## Verification Plan

```bash
uv run python -m unittest tests.tabular.test_transforms -v
uv run python -m unittest tests.tabular.test_plotting -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/tabular/data_preparation_pca.ipynb
```
