# Time-Series Modeling, Evaluation & Gap Remediation Plan (v2 — Aligned with `estatecnica.tabular`)

Date: 2026-12-19
Status: Focused helpers implemented; broader plan remains draft
Target Domain: `estatecnica.time_series`

## Goal Description

Expand `estatecnica.time_series` into a complete **time-series modeling, interval forecasting, validation, and backtesting** toolkit whose API mirrors the conventions already established in `estatecnica.tabular`, while fixing existing gaps and removing legacy transition aliases cleanly.

Specifically, this plan:
1. **Aligns time-series modeling with `estatecnica.tabular`**: introduces `make_*_forecaster(...)` builder functions returning unfitted `BaseEstimator`-compatible forecasters (`.fit(y, exog=None)`, `.predict(steps, exog=None)`, `.forecast(steps, exog=None, confidence_level=0.95)`), paired with `validation.py` (`rolling_origin_folds`, `cross_validate_forecaster`, `compare_forecasters_on_validation`), `compare_forecasters`, `forecast_metrics`, and diagnostic plots in `estatecnica.time_series.plotting`.
2. **Includes optional bounded AIC/BIC order selection** for ARIMA and ETS (`auto_order=True` / `auto_select=True` + `select_arima_order`).
3. **Removes legacy compatibility aliases and deprecated frequency usage cleanly** (no legacy wrappers kept) and updates tests, docs, and both time-series showcase notebooks accordingly.
4. **Builds strictly on existing dependencies** (`statsmodels`, `scikit-learn`, `scipy`, `numpy`, `pandas`).

---

## Alignment with Existing `estatecnica` Patterns

| Concept | Existing `estatecnica.tabular` Pattern | Aligned `estatecnica.time_series` Design |
| --- | --- | --- |
| **Model Builders** | `make_svm_classifier(...)`, `make_knn_classifier(...)`, `make_logistic_classifier(...)`, `make_kmeans(...)` return unfitted `BaseEstimator` / `Pipeline` objects | `make_naive_forecaster()`, `make_seasonal_naive_forecaster(...)`, `make_drift_forecaster(...)`, `make_arima_forecaster(...)`, `make_ets_forecaster(...)`, `make_theta_forecaster(...)`, `make_stl_forecaster(...)`, `make_lag_forecaster(...)` |
| **Custom Estimators** | `HardMarginSVM(ClassifierMixin, BaseEstimator)`, `OutlierClipper(TransformerMixin, BaseEstimator)` | Base/concrete `BaseEstimator` forecasters supporting `sklearn.base.clone`, `.fit(y, exog=None)`, `.predict(steps, exog=None) -> pd.Series`, and `.forecast(...) -> ModelForecastResult` |
| **Splitting** | `split_classification_data(...) -> ClassificationSplit(NamedTuple)` | `split_time_series(...) -> TimeSeriesSplit(NamedTuple)` (`train`, `validation`, `test` — preserves 3-tuple unpacking `train, val, test = split_time_series(...)`) |
| **Validation & CV** | `validation.py`: `stratified_folds`, `cross_validate_classifier`, `compare_classifiers_on_validation` | `validation.py`: `rolling_origin_folds`, `cross_validate_forecaster`, `compare_forecasters_on_validation` |
| **Model Comparison** | `compare_classifiers(models, X, y, cv=5)` returning `status="ok" \| "failed"`, `error`, mean/std | `compare_forecasters(models, y, initial_train_size, horizon, step=1, expanding=True)` cloning each model per fold and reporting `status="ok" \| "failed"`, `error`, mean/std |
| **Metrics** | `classification_metrics(y_true, y_pred) -> Dict` | `forecast_metrics(y_true, y_pred, ...) -> Dict[str, float]` (`rmse`, `mae`, `mape`, `smape`, `mase`, interval `coverage`, `mean_width`, `winkler_score`) |
| **Plots** | Separate `estatecnica.tabular.plotting` module; plots take computed results/models and accept `show=True`, returning `Axes` | Separate `estatecnica.time_series.plotting` module; adds `plot_forecast_with_intervals`, `plot_residual_diagnostics`, `plot_backtest_errors` |

---

## Audit of Gaps & Legacy Items Being Cleaned Up

### Functional Gaps in Current `src/estatecnica/time_series/`
- **No fitted statistical or ML forecasting models** beyond 5 baselines and OLS `fourier_features_forecast` ([time_series_data_forecast.ipynb](../../notebooks/showcase/time_series/time_series_data_forecast.ipynb) stops right after `find_d_parameter` and `suggest_arima_orders` without fitting ARIMA).
- **Point-only `ForecastResult`** (no `fitted`, `residuals`, `aic`/`bic`, or prediction intervals `lower`/`upper`).
- **Incomplete evaluation & test-set leakage in `TimeSeriesForecaster`**: only `root_mean_squared_error` exists; `TimeSeriesForecaster.__init__` creates `self.val_ts` and leaves it unused while `_refresh_baselines()` evaluates immediately on `self.test_ts`.
- **Missing diagnostics & transforms**: no `KPSS` stationarity test, no robust `STL` decomposition, no post-fit residual diagnostic summary (`Ljung–Box` + normality + `ARCH-LM`), no regularity/missing-timestamp check, no differencing/Box–Cox inverses, and no causal lag/calendar/Fourier feature builders.
- **Frequency bugs**: `trend_analysis()` in [analysis.py](../../src/estatecnica/time_series/analysis.py) hardcodes `freq="D"` for `future_index`, and `fourier_features()` hardcodes `.asfreq("D")` (inserting `NaN`s on irregular trading-day data such as [AAPL_sample_data.csv](../../data/AAPL_sample_data.csv)) and deprecated `freq="A"` (verified `FutureWarning` in `statsmodels 0.14.6`).

### Legacy Items Removed (Switch Without Keeping Legacy Aliases)
Verified locations across `src/`, `tests/`, `notebooks/`, and `README.md`:
- [__init__.py](../../src/estatecnica/time_series/__init__.py) & [forecast.py](../../src/estatecnica/time_series/forecast.py): remove `TimeSeriesForcastor`, `sim_drift` / `season_naive` aliases in `plot_pred_basic`, and abbreviated attributes (`aver_pred`/`aver_rmse`, `sim_drift_pred`/`sim_drift_rmse`, `seasonal_week_pred`/`seasonal_week_rmse`) in favor of consistent `average_*`, `drift_*`, `seasonal_naive_*` naming.
- [transforms.py](../../src/estatecnica/time_series/transforms.py): remove `daily_to_weekly_and_yearly` (canonical: `calendar_aggregates`).
- [analysis.py](../../src/estatecnica/time_series/analysis.py): remove `autocorrelation_Ljung_box`, `day_of_week_pattern`, `month_pattern`, `week_of_year_pattern`, `fourier_features_capture`, `time_step_lag_linear_regression_plot`, `time_step_linear_regression_fit`, `lag_linear_regression_fit`; switch `fourier_features` default `freq="A"` → `freq="YE"`.
- Update callers in [test_analysis.py](../../tests/time_series/test_analysis.py), [README.md](../../README.md), [time_series_data_forecast.ipynb](../../notebooks/showcase/time_series/time_series_data_forecast.ipynb), and [time_series_data_nature_discovery.ipynb](../../notebooks/showcase/time_series/time_series_data_nature_discovery.ipynb).

---

## User Review Required

> [!WARNING]
> **Breaking Removal of Legacy Aliases**:
> Per your decision, legacy aliases (`TimeSeriesForcastor`, `autocorrelation_Ljung_box`, `fourier_features_capture`, `daily_to_weekly_and_yearly`, `day_of_week_pattern`, `month_pattern`, `week_of_year_pattern`, `sim_drift`/`season_naive` shorthands, and `freq="A"`) will be removed rather than kept deprecated. All in-repo tests, docs, and showcase notebooks will be updated in the same change.

> [!IMPORTANT]
> **`TimeSeriesForecaster` Validation Hygiene**:
> To prevent test-set leakage, `TimeSeriesForecaster` will score baselines on `val_ts` by default (via `baseline_forecasts(split="val")` / `evaluate_baselines(split="val"|"test")`) instead of automatically scoring `test_ts` in `__init__`.

---

## Proposed Changes

```mermaid
flowchart LR
    TS["pd.Series (DatetimeIndex)"] --> TR["transforms.py: TimeSeriesSplit, regularity, diff/boxcox"]
    TR --> FE["features.py: causal lags, rolling, calendar, Fourier"]
    TR --> ST["stats_tests.py: ADF + KPSS, STL, residual diagnostics"]
    TR --> MOD["modeling.py: make_*_forecaster (ARIMA, ETS, Theta, STL, LagML, baselines)"]
    FE --> MOD
    MOD --> VAL["validation.py: rolling_origin_folds, cross_validate_forecaster, compare_forecasters_on_validation"]
    MOD --> EV["evaluation.py: forecast_metrics, compare_forecasters"]
    VAL --> EV
    MOD --> PLT["plotting.py: intervals, residual diagnostics, backtest curves"]
    EV --> PLT
```

---

### 1. Transforms, Features, and Statistical Diagnostics

#### [MODIFY] [transforms.py](../../src/estatecnica/time_series/transforms.py)
- Remove `daily_to_weekly_and_yearly`.
- Return `TimeSeriesSplit(NamedTuple)` (`train`, `validation`, `test`) from `split_time_series` (backward-compatible with 3-tuple unpacking).
- Add `RegularityReport` & `check_series_regularity(ts)` (monotonicity, duplicate timestamps, inferred frequency, missing timestamps, `NaN` count).
- Do not infer a future step from an irregular, frequency-free index. Use the implemented `future_time_index(history_index, steps, frequency=None)` when a frequency is known or supplied; otherwise require caller-supplied future dates.
- Add `difference_series(ts, order=1, seasonal_period=0)` / `invert_difference(differenced, anchor, order=1, seasonal_period=0)`.
- Add `boxcox_transform(ts, lmbda=None)` / `invert_boxcox(transformed, lmbda)`.

#### [NEW] [features.py](../../src/estatecnica/time_series/features.py)
- `make_lag_features(ts, lags=(1, 7), rolling_windows=()) -> pd.DataFrame`: builds causal lag columns and `shift(1)`-guarded rolling mean/std features.
- `make_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame`: cyclical `sin`/`cos` and integer calendar features.
- `make_fourier_features(index, period, order=3, basis="elapsed", origin=None, start_position=0) -> pd.DataFrame` (implemented): elapsed-calendar periods use `Timedelta` and an explicit phase origin across chunks; observation periods use a row count and continuing start position. Neither interpretation should be silently substituted for the other.

#### [MODIFY] [stats_tests.py](../../src/estatecnica/time_series/stats_tests.py)
- Add `KPSSResult` & `stationary_test_kpss(ts, regression="c", significance=0.05)` (lazy `statsmodels.tsa.stattools.kpss`).
- Add `stationarity_summary(ts, significance=0.05)` combining ADF + KPSS.
- Add `STLResult` & `stl_decompose(ts, period, robust=True)` (lazy `statsmodels.tsa.seasonal.STL`).
- Add `ResidualDiagnostics` & `diagnose_residuals(residuals, lags=10, alpha=0.05)` running Ljung–Box (`acorr_ljungbox`), normality (`jarque_bera` / `shapiro`), and Engle's ARCH-LM test (`het_arch`).

---

### 2. Aligned Forecaster Estimators & Model Builders

#### [NEW] [modeling.py](../../src/estatecnica/time_series/modeling.py)

Mirror `tabular/classification.py` (`HardMarginSVM` + `make_*` functions):

1. **Result Contracts**:
   - `ModelForecastResult` dataclass: `method`, `predictions`, `lower`, `upper`, `confidence_level`, `fitted`, `residuals`, `aic`, `bic`, `params`, `metadata`.
   - `ArimaSelectionResult` dataclass: `best_order`, `criterion`, `candidates: pd.DataFrame`.

2. **Order Selection Helper**:
   - `select_arima_order(y, max_p=3, max_d=2, max_q=3, seasonal_order=(0, 0, 0, 0), criterion="aic", exog=None) -> ArimaSelectionResult`: bounded AIC/BIC search anchored by `find_d_parameter` and `suggest_arima_orders`.

3. **Unfitted `BaseEstimator` Forecasters & `make_*` Builders**:
   Each builder returns an unfitted `BaseEstimator`-compatible forecaster implementing `.fit(y, exog=None)`, `.predict(steps=1, exog=None) -> pd.Series`, and `.forecast(steps=1, exog=None, confidence_level=0.95) -> ModelForecastResult` (working seamlessly with `sklearn.base.clone`):
   - `make_naive_forecaster() -> NaiveForecaster`
   - `make_seasonal_naive_forecaster(seasonal_period: int = 7) -> SeasonalNaiveForecaster`
   - `make_drift_forecaster(window: Optional[int] = None) -> DriftForecaster`
   - `make_arima_forecaster(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend=None, auto_order=False, max_p=3, max_d=2, max_q=3, criterion="aic") -> ArimaForecaster`
   - `make_ets_forecaster(error="add", trend=None, seasonal=None, seasonal_periods=None, damped_trend=False, auto_select=False, criterion="aic") -> EtsForecaster`
   - `make_theta_forecaster(period=None, deseasonalize=True) -> ThetaForecaster`
   - `make_stl_forecaster(period: int, model_order=(1, 1, 0)) -> StlForecaster`
   - `make_lag_forecaster(lags=(1, 7), rolling_windows=(), calendar_features=True, estimator=None) -> LagForecaster` (defaults to scaled `Ridge(alpha=1.0)` pipeline; produces recursive multi-step forecasts and residual-quantile intervals).

---

### 3. Validation, Evaluation & Cross-Validation

#### [NEW] [validation.py](../../src/estatecnica/time_series/validation.py)
Mirrors `tabular/validation.py`:
- `rolling_origin_folds(y, initial_train_size, horizon, step=1, gap=0, expanding=True) -> list[tuple[np.ndarray, np.ndarray]]` (implemented; fold lengths are observation counts, with an optional excluded gap).
- `cross_validate_forecaster(model, y, initial_train_size, horizon, step=1, expanding=True, seasonal_period=1) -> pd.DataFrame` (per-fold `fold`, `n_train`, `n_validation`, `rmse`, `mae`, `smape`, `mase`)
- `compare_forecasters_on_validation(models: Mapping[str, Any], y_train, y_validation, seasonal_period=1) -> pd.DataFrame` (clones each model, fits `y_train`, scores `y_validation`, reports `status="ok"|"failed"` and `error`)

#### [NEW] [evaluation.py](../../src/estatecnica/time_series/evaluation.py)
Mirrors `tabular/analysis.py` metrics + comparison style:
- `mean_absolute_error`, `mean_absolute_percentage_error`, `symmetric_mean_absolute_percentage_error`, `mean_absolute_scaled_error`
- `interval_metrics(actual, lower, upper, confidence_level=0.95) -> Dict[str, float]` (`coverage`, `mean_width`, `winkler_score`)
- `forecast_metrics(y_true, y_pred, insample=None, seasonal_period=1, lower=None, upper=None, confidence_level=0.95) -> Dict[str, float]`
- `compare_forecasters(models: Mapping[str, Any], y, initial_train_size, horizon, step=1, expanding=True, seasonal_period=1) -> pd.DataFrame` (clones models across rolling-origin folds; reports `status`, `error`, and metric `mean`/`std`)

---

### 4. Cleanup of `analysis.py`, `forecast.py`, `plotting.py`, Exports, Tests & Notebooks

#### [MODIFY] [forecast.py](../../src/estatecnica/time_series/forecast.py)
- Remove `TimeSeriesForcastor`, `sim_drift` / `season_naive` aliases, and abbreviated attribute names (`aver_*`, `sim_drift_*`, `seasonal_week_*`).
- Update `TimeSeriesForecaster` so `baseline_forecasts(split="val")` defaults to `val_ts` (explicit `split="test"` for final check), keeping `naive_pred`, `average_pred`, `drift_pred`, `seasonal_naive_pred`, `recent_drift_pred` (and matching `*_rmse`).

#### [MODIFY] [analysis.py](../../src/estatecnica/time_series/analysis.py)
- Remove all legacy compatibility wrappers (`autocorrelation_Ljung_box`, `day_of_week_pattern`, `month_pattern`, `week_of_year_pattern`, `fourier_features_capture`, `time_step_lag_linear_regression_plot`, `time_step_linear_regression_fit`, `lag_linear_regression_fit`).
- Fix `fourier_features(freq="YE", order=5)` (removing `"A"` deprecation warning) and avoid `.asfreq("D")` `NaN` corruption on irregular series.
- Fix `trend_analysis()` to use `infer_step_delta(self.ts.index)` instead of hardcoding `freq="D"`.

#### [MODIFY] [plotting.py](../../src/estatecnica/time_series/plotting.py)
- Add `plot_forecast_with_intervals(train, result: ModelForecastResult, actual=None, ax=None, show=True)`
- Add `plot_residual_diagnostics(residuals: pd.Series, lags=20, axes=None, show=True)`
- Add `plot_forecaster_comparison` / `plot_backtest_errors(scores: pd.DataFrame, metric="rmse", ax=None, show=True)`

#### [MODIFY] [__init__.py](../../src/estatecnica/time_series/__init__.py)
- Remove `TimeSeriesForcastor`.
- Export `TimeSeriesAnalyzer`, `TimeSeriesForecaster`, `TimeSeriesSplit`, `ModelForecastResult`, `ArimaSelectionResult`, `make_*_forecaster` builders, `select_arima_order`, `split_time_series`, `rolling_origin_folds`, `cross_validate_forecaster`, `compare_forecasters_on_validation`, `compare_forecasters`, `forecast_metrics`, `diagnose_residuals`, `stationary_test_kpss`, `stationarity_summary`, `stl_decompose`.

#### [NEW] Tests, Notebooks & Docs
- [NEW] [test_modeling.py](../../tests/time_series/test_modeling.py): builder/clone contract, ARIMA (`order` + `auto_order=True`), ETS (`auto_select=True`), Theta, STLForecast, LagForecaster intervals, irregular index handling.
- [NEW] [test_validation.py](../../tests/time_series/test_validation.py): `TimeSeriesSplit` unpacking & attributes, `rolling_origin_folds` (expanding vs sliding), `cross_validate_forecaster`, `compare_forecasters_on_validation` failure reporting.
- [NEW] [test_evaluation.py](../../tests/time_series/test_evaluation.py): `MAE`, `MAPE` zero-guard, `sMAPE`, `MASE`, Winkler/coverage, `compare_forecasters` failure isolation.
- [NEW] [test_features.py](../../tests/time_series/test_features.py): causal lag shifting, calendar & Fourier features on irregular indices.
- [MODIFY] [test_analysis.py](../../tests/time_series/test_analysis.py), [test_forecast.py](../../tests/time_series/test_forecast.py), [test_stats_tests.py](../../tests/time_series/test_stats_tests.py), [test_transforms.py](../../tests/time_series/test_transforms.py), [test_plotting.py](../../tests/time_series/test_plotting.py): remove removed-legacy tests, add coverage for new transforms/KPSS/STL/residuals/plots.
- [MODIFY] [time_series_data_forecast.ipynb](../../notebooks/showcase/time_series/time_series_data_forecast.ipynb) & [time_series_data_nature_discovery.ipynb](../../notebooks/showcase/time_series/time_series_data_nature_discovery.ipynb): replace removed legacy names and complete the ARIMA / ETS / Theta / Lag-ML modeling & backtesting workflow in `time_series_data_forecast.ipynb`.
- [MODIFY] [README.md](../../README.md) & [time-series-domain-spec.md](../../docs/specs/time-series-domain-spec.md).

---

## Verification Plan

### Automated Tests

```bash
uv run python -m unittest tests.time_series.test_modeling -v
uv run python -m unittest tests.time_series.test_validation -v
uv run python -m unittest tests.time_series.test_evaluation -v
uv run python -m unittest tests.time_series.test_features -v
uv run python -m unittest discover -s tests -v
```

### Manual Verification

1. Execute both updated time-series showcase notebooks cleanly under `uv`:
   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/time_series/time_series_data_nature_discovery.ipynb
   uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/time_series/time_series_data_forecast.ipynb
   ```
2. Verify zero `FutureWarning` from `freq="A"`, confirm `AAPL_sample_data.csv` works without `NaN` corruption, and verify that residual diagnostics, interval bands, and rolling-origin comparisons render cleanly.
