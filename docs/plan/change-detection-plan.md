# Change Detection Implementation Plan (Revised v2)

Date: 2026-12-18
Status: Core online monitoring implemented in a package; later increments remain planned
Target Domain: `estatecnica.time_series`

## Implementation Progress

The first increment is available in `estatecnica.time_series.change_detection`:
strict ordered-Series validation, fixed-baseline mean CUSUM and EWMA,
timestamped result tables, alarm evaluation, seeded mean-shift simulation,
plots, tests, and a showcase notebook. The implementation accepts separate
baseline and monitoring Series and does not reset on alarm. Residual monitoring,
offline changepoints, and the other chart families below remain proposals.
The online increment also includes a 30-observation baseline default,
advisory baseline diagnostics, finite-horizon Gaussian CUSUM limit calibration,
persistent CUSUM/EWMA monitors, alarm-event counts, and elapsed detection delay.
The APIs and leakage claims in those sections require the review recorded in
the implementation discussion before they are built.

## Goal Description

Add a reusable, well-tested **change detection** module (`estatecnica.time_series.change_detection`) aligned with industrial standards across three pillars:

1. **Online / Sequential Process Monitoring (SPC & Streaming)** — detecting mean, variance/dispersion, or model-residual shifts as observations arrive (**Tabular CUSUM** with onset backtracking & FIR, **Scale CUSUM**, **EWMA Control Chart**, **Shewhart $I$-MR**, **Page–Hinkley**, and **ETS / ARIMA Residual Monitoring**).
2. **Offline / Retrospective Changepoint & Structural Break Detection** — locating single or multiple unknown or known-date regime breaks in level, variance, or linear trend (**PELT**, **Binary Segmentation**, **Pettitt's Test**, **Chow Test**, and **OLS-CUSUM**).
3. **Evaluation & Synthetic Benchmarking** — quantitative detection metrics (detection delay, false-alarm rate, tolerance-window changepoint F1 / Hausdorff) plus deterministic synthetic regime-shift generators.

Following `AGENTS.md` and [time-series-domain-spec.md](../../docs/specs/time-series-domain-spec.md), the design uses small, composable pure functions over `pandas.Series` with `DatetimeIndex`, structured dataclass/DataFrame returns, optional Matplotlib plots, and zero new external dependencies (`numpy`, `pandas`, `scipy`, `statsmodels`).

---

## Industrial Standards Audit: Gap Analysis vs. Initial Draft

Comparing the initial draft against industrial practice (ISO 7870 / Montgomery SPC, NIST e-Handbook, `ruptures`, R `changepoint`, `river`, and econometrics) identified the following additions incorporated into this revision:

| Area | What Was Missing in Draft v1 | Industrial Standard & Planned Remedy |
| --- | --- | --- |
| **Autocorrelated Series** | Draft v1 handled trend/seasonality via `ExponentialSmoothing`, but not stationary autocorrelation (AR/ARMA), where raw CUSUM/EWMA suffers severe false alarms. Also assumed `ExponentialSmoothing.apply()`, which does not exist in `statsmodels 0.14.6`. | Verified `ETSModel.smooth(params)` and `SARIMAX.filter(params)` in `statsmodels 0.14.6` for leakage-free 1-step-ahead filtering. Support both `"ets"` and `"arima"` residual monitoring, and handle irregular/trading-day indices (`freq=None`, e.g., `AAPL_sample_data.csv`). |
| **Online Variance Shifts** | Only mean shifts were monitored in CUSUM/EWMA ($I$-MR only catches $\ge 3\sigma$ single-step spikes). | Add **Hawkins–Olwell Scale CUSUM** ($v_t = (\|z_t\|^{1/2} - 0.82218)/0.34914$) / EWMA dispersion monitoring to catch persistent volatility/variance regimes. |
| **CUSUM Diagnostics & FIR** | Draft v1 flagged alarms without estimating *when* the shift started ($\hat{\tau}$) or the post-shift mean, and omitted Fast Initial Response (FIR). | Track consecutive non-zero run lengths $N_t^+, N_t^-$ to return estimated `onset_index` and `post_shift_mean`, plus optional `fir=True` ($C_0^\pm = h/2$, Lucas & Crosier 1982). |
| **Baseline-Free Streaming** | Tabular CUSUM & EWMA require a separate baseline $\mu_0, \sigma_0$. | Add **Page–Hinkley Test** (`page_hinkley_detect`) in Phase 2 for sequential drift detection with an online running mean (standard in streaming telemetry / `river`). |
| **L2 Noise Calibration & MBIC** | Using raw series variance in L2 PELT inflates $\hat{\sigma}^2$ when step shifts exist, masking true breaks; BIC alone can over-segment. | Estimate $\hat{\sigma}$ via first-difference robust MAD ($\text{MAD}(\Delta x) / (\sqrt{2} \cdot 0.67449)$, standard in R `changepoint`/`ruptures`) and support `penalty="mbic"` (Zhang & Siegmund 2007) alongside `"bic"`, `"aic"`, and float penalties. |
| **Linear-Trend & Known-Date Breaks** | Only flat mean/variance segments were covered; trended series get over-segmented into staircases. | Add piecewise linear cost (`model="linear"`) in PELT / Binary Segmentation, **Chow Test** for known intervention dates, and `statsmodels` **OLS-CUSUM** (`breaks_cusumolsresid`) in Phase 2/3. |
| **Multi-Break Nonparametric** | Pettitt's test finds only a single break; heavy-tailed series with multiple breaks had no robust option. | Add `model="l1"` (median/MAD piecewise cost) in Binary Segmentation / PELT (or recursive Pettitt / windowed KS in Phase 3). |
| **Detector Evaluation** | No metrics to compare detectors or tune $h, L, \beta$ quantitatively. | Add `evaluate_online_alarms` (detection delay, false-alarm count/rate) and `evaluate_changepoints` (tolerance-window precision/recall/F1, Hausdorff error). |

---

## Industrial Standards Reference Matrix

| Problem Type | Method | Primary Use Case | Industrial Standard Status | Planned Phase |
| --- | --- | --- | --- | --- |
| **Online Location SPC** | **Two-Sided Tabular CUSUM** (Page 1954; Montgomery) | Small-to-moderate mean shifts ($0.5\sigma$–$2\sigma$) with onset estimation & optional FIR | **Gold standard** (ISO 7870-4 / NIST SPC) | **Phase 1** |
| **Online Scale SPC** | **Hawkins–Olwell Scale CUSUM** | Persistent variance/volatility increases or decreases | **SPC standard** for dispersion monitoring | **Phase 1** |
| **Online Location SPC** | **EWMA Control Chart** (Roberts 1959) | Small persistent shifts; smoothed tracking with exact time-varying limits | **Gold standard** (exponential-smoothing SPC) | **Phase 1** |
| **Online Baseline SPC** | **Shewhart $I$-MR Chart** | Sudden large spikes ($\ge 3\sigma$), moving-range dispersion, optional run rules | Baseline industrial SPC standard | **Phase 1** |
| **Model-Residual SPC** | **ETS / ARIMA Residual Monitor** (`ETSModel.smooth` / `SARIMAX.filter` + CUSUM/EWMA + Trigg TS) | Series with **trend, seasonality, or autocorrelation** | **Standard** in demand forecasting & continuous manufacturing | **Phase 1** |
| **Offline Multi-Break** | **PELT** (Killick et al. 2012) (`"l2"`, `"normal"`, `"linear"`) | Optimal multiple changepoints in mean, mean+variance, or linear trend (with MBIC/BIC & diff-MAD scaling) | **De facto modern standard** (`ruptures`, R `changepoint`) | **Phase 2** |
| **Offline Multi-Break** | **Binary Segmentation** (`"l2"`, `"l1"`, `"normal"`, `"linear"`) | Fast top-$K$ or penalty-stopped segmentation; supports robust `"l1"` median shifts | Classic fast / fixed-$K$ standard | **Phase 2** |
| **Offline Single Break** | **Pettitt's Test** (1979) | Nonparametric single median/distribution shift | Standard in hydrology, climate & skewed data | **Phase 2** |
| **Structural Break** | **Chow Test** & **OLS-CUSUM** | Known intervention date (`chow_test`) or linear-regression stability (`breaks_cusumolsresid`) | Econometric & business-intervention standard | **Phase 2** |
| **Streaming Drift** | **Page–Hinkley Test** | Online drift detection without a fixed pre-labeled baseline | Standard in streaming ML (`river` / MOA) | **Phase 2** |
| **Online Probabilistic / Dist. Drift** | **BOCPD** (Adams & MacKay 2007) & **Sliding-Window KS / Mann–Whitney** | Streaming posterior run-length probability; nonparametric two-window distribution drift | Widely used in cloud observability, finance & MLOps | **Phase 3 (Optional)** |

---

## User Review Required

> [!IMPORTANT]
> **Verified `statsmodels` Filtering Mechanism (No Look-Ahead Leakage)**:
> In the repo's installed `statsmodels` (`0.14.6`), `HoltWintersResults` has no `.apply()` method. Instead, `ETSModel(...).smooth(baseline_fit.params)` (for SES, Holt, and Holt-Winters) and `SARIMAX(...).filter(baseline_fit.params)` (for ARIMA/SARIMAX) perform exact fixed-parameter 1-step-ahead filtering over the monitoring window without re-optimizing on shifted data. Irregular indices with `freq=None` (like `data/AAPL_sample_data.csv`) will be filtered on positional arrays internally while preserving the original `DatetimeIndex` on outputs.

> [!IMPORTANT]
> **Pure NumPy/SciPy/Statsmodels vs. Adding `ruptures`**:
> Implementing **PELT** (`"l2"`, `"normal"`, `"linear"`), **Binary Segmentation**, and **Pettitt's test** in pure `numpy`/`scipy` keeps dependencies lightweight per `AGENTS.md`. If specialized kernel/Mahalanobis multivariate costs are needed later, an optional `ruptures` adapter can be added cleanly.

---

## Open Questions

1. **Phasing**: Should we implement **Phase 1 + Phase 2 together**, or land **Phase 1** (CUSUM, Scale CUSUM, EWMA, $I$-MR, ETS/ARIMA residual monitoring) first and **Phase 2** (PELT, Binary Segmentation, Pettitt, Chow/OLS-CUSUM, Page–Hinkley, evaluation metrics) in a second PR?
2. **Missing Values (`NaN`) Policy**: Confirm rejecting `NaN` values with `ValueError` by default (matching `tabular.outliers`), rather than silently dropping timestamps and distorting smoothing weights/lags.
3. **`TimeSeriesAnalyzer` Integration**: Confirm keeping standalone functions in `estatecnica.time_series.change_detection` (re-exported in `estatecnica.time_series`) as the primary API, with optional thin wrapper methods on `TimeSeriesAnalyzer`.
4. **Baseline Scale Default**: Confirm `scale_method="std"` as default, with `"moving_range"` ($\overline{MR}/1.128$) and `"mad"` ($1.4826 \times \text{MAD}$) available.

---

## Proposed Architecture & File Changes

```mermaid
flowchart LR
    TS["pd.Series (DatetimeIndex)"] --> V["change_detection input validation"]
    V --> ON["Online SPC: cusum_detect / scale_cusum_detect / ewma_chart / imr_chart / page_hinkley_detect"]
    V --> RES["Residual SPC: residual_change_monitor (ETSModel.smooth / SARIMAX.filter + CUSUM/EWMA)"]
    V --> OFF["Offline Breaks: pelt_detect / binary_segmentation / pettitt_test / chow_test"]
    ON --> PLT["plotting.py: plot_cusum_chart / plot_ewma_chart"]
    RES --> PLT
    OFF --> PLT2["plotting.py: plot_changepoints"]
    ON --> EV["Evaluation: evaluate_online_alarms / evaluate_changepoints"]
    OFF --> EV
```

---

### 1. Core Change Detection Module

#### [MODIFY] `src/estatecnica/time_series/change_detection/`

The package already contains `online.py`, `calibration.py`, `evaluation.py`,
`results.py`, and `__init__.py`. Extend those modules or add focused modules for
new chart families; do not create a competing `change_detection.py` file.

1. **Baseline Estimation & Input Validation**:
   - `estimate_baseline_stats(baseline: pd.Series, scale_method: Literal["std", "mad", "moving_range"] = "std") -> tuple[float, float]`
   - `estimate_noise_std(series: pd.Series, method: Literal["diff_mad", "diff_std", "mad", "std"] = "diff_mad") -> float` (robust noise scale for offline L2 segmentation so step jumps do not inflate $\hat{\sigma}$).
   - Existing online validators require finite numeric values, ordered unique timestamps, at least 30 baseline observations by default, and monitoring after the baseline. Proposed offline detectors must define their own minimum segment and missing-value policies.

2. **Online Sequential SPC Detectors (existing core and proposed additions)**:
   - Existing `CusumResult` contains `target`, `sigma`, `k`, `h`, and a table of `value`, `z_score`, positive/negative CUSUM, alarmed rows, and distinct alarm events. It exposes `alarm_indices`, `alarm_event_indices`, and `first_alarm`.
   - Existing: `cusum_detect(baseline, monitoring, target=None, sigma=None, scale_method="std", k=0.5, h=5.0, min_baseline_size=30) -> CusumResult`.
   - Proposed additions such as FIR and reset behavior must preserve the separate baseline/monitoring contract and document how event counting changes.
     - Proposed `fir=True` initializes $C_0^+ = C_0^- = h / 2$.
     - Proposed run lengths $N_t^+, N_t^-$ could estimate changepoint onset $\hat{\tau}$ and post-shift mean $\hat{\mu}_1$.
   - Proposed `scale_cusum_detect(baseline, monitoring, target=None, sigma=None, scale_method="std", k=0.5, h=5.0, min_baseline_size=30) -> CusumResult`
     - Hawkins–Olwell variance/scale CUSUM on $v_t = (|z_t|^{1/2} - 0.82218) / 0.34914$.
   - Existing `EwmaResult` contains `target`, `sigma`, `lam`, `width`, `exact_limits`, and a timestamped table with EWMA values, limits, alarmed rows, and alarm events.
   - Existing: `ewma_chart(baseline, monitoring, target=None, sigma=None, scale_method="std", lam=0.2, width=3.0, exact_limits=True, min_baseline_size=30) -> EwmaResult`.
   - `ImrResult` & `imr_chart(series, baseline=None, baseline_size=None, width=3.0, check_run_rules=False) -> ImrResult`
     - Standard Individuals & Moving Range chart ($d_2 = 1.128$, $D_4 = 3.267$), with optional Western Electric Zone-A/side-of-center run rules (`nelson_8_one_side`).
   - `ResidualMonitorResult` & `residual_change_monitor(series, baseline_size, model="ets", trend=None, seasonal=None, seasonal_periods=None, order=(1, 0, 0), detector="cusum", detector_kwargs=None, scale_method="std") -> ResidualMonitorResult`
     - Lazily imports `ETSModel` / `SARIMAX` from `statsmodels`.
     - Fits **only** on `series.iloc[:baseline_size]`, filters the full series with frozen parameters (`ETSModel(...).smooth(params)` or `SARIMAX(...).filter(params)`), estimates residual $\sigma_e$ from the baseline residuals, and runs `cusum_detect`, `scale_cusum_detect`, or `ewma_chart` on the monitoring residuals alongside Trigg's tracking signal.

3. **Offline Changepoints, Structural Breaks, Streaming Drift & Evaluation (Phase 2)**:
   - `ChangepointResult` dataclass (`method`, `cost_model`, `changepoint_positions`, `changepoint_indices`, `segments` DataFrame, `penalty`, `statistic`, `pvalue`).
   - `pelt_detect(series, model="l2", penalty="mbic", min_size=5, jump=1) -> ChangepointResult`
     - `"l2"` (mean shift normalized by `diff_mad` $\hat{\sigma}^2$), `"normal"` (mean + variance shift), and `"linear"` (piecewise linear trend shift).
     - Supports `"mbic"`, `"bic"`, `"aic"`, or explicit float penalty.
   - `binary_segmentation(series, model="l2", n_changepoints=None, penalty="mbic", min_size=5) -> ChangepointResult`
     - Supports `"l2"`, `"l1"` (robust median cost), `"normal"`, and `"linear"`.
   - `pettitt_test(series, alpha=0.05) -> ChangepointResult`
   - `chow_test(series, break_at, trend_order=1) -> ChangepointResult`
     - Exact $F$-test for structural break in level/trend at a known date or integer index.
   - `ols_cusum_test(series, trend_order=1, significance=0.05) -> ChangepointResult`
     - Lazy wrapper around `statsmodels.stats.diagnostic.breaks_cusumolsresid`.
   - `page_hinkley_detect(series, delta=0.005, threshold=50.0, min_obs=10, direction="both") -> PageHinkleyResult`
     - Baseline-free sequential drift detector using online running mean.
   - **Evaluation Helpers**:
     - Existing: `evaluate_online_alarms(result, true_change=None) -> Dict[str, Any]` counts false alarm events and returns detection delay in steps and elapsed time. New evaluation APIs should use this event/active-alarm distinction.
     - `evaluate_changepoints(predicted_positions, true_positions, tolerance=5) -> Dict[str, float]` (`precision`, `recall`, `f1`, `hausdorff_distance`).

---

### 2. Simulation, Plotting, Exports, Tests & Showcase

#### [MODIFY] [simulation.py](../../src/estatecnica/time_series/simulation.py)
- Add `generate_regime_shift_values` and `generate_regime_shift_dataframe` (supporting piecewise means, variances, and linear slopes for ground-truth testing).

#### [MODIFY] [plotting.py](../../src/estatecnica/time_series/plotting.py)
- Add `plot_cusum_chart`, `plot_ewma_chart`, `plot_imr_chart`, and `plot_changepoints` (all accepting precomputed result objects and `show: bool = True`).

#### [MODIFY] [__init__.py](../../src/estatecnica/time_series/__init__.py) & [analysis.py](../../src/estatecnica/time_series/analysis.py)
- Export primary classes and functions from `estatecnica.time_series`; optionally add thin delegating wrappers on `TimeSeriesAnalyzer`.

#### [NEW] [test_change_detection.py](../../tests/time_series/test_change_detection.py) & [MODIFY] [test_plotting.py](../../tests/time_series/test_plotting.py)
- Unit tests covering stationary false-alarm control, mean & scale CUSUM shifts, FIR & onset backtracking, exact vs asymptotic EWMA limits, ETS/ARIMA residual monitoring on trended/seasonal/AR(1) series, `AAPL_sample_data.csv` irregular-index compatibility, PELT (`"l2"`, `"normal"`, `"linear"`) + MBIC/diff-MAD calibration, Binary Segmentation (`"l1"` robust test), Pettitt, Chow test, Page–Hinkley, evaluation metrics, and plotting axes.

#### [MODIFY] `notebooks/showcase/time_series/change_detection.ipynb`
- End-to-end showcase covering online SPC (mean + scale CUSUM, EWMA, $I$-MR), the autocorrelation/trend pitfall fixed by ETS/ARIMA residual monitoring, offline PELT/Chow/Pettitt on synthetic shifts and `data/AAPL_sample_data.csv`, and quantitative evaluation metrics.

#### [MODIFY] [time-series-domain-spec.md](../../docs/specs/time-series-domain-spec.md) & [README.md](../../README.md)

---

## Verification Plan

### Automated Tests

```bash
uv run python -m unittest tests.time_series.test_change_detection -v
uv run python -m unittest tests.time_series.test_plotting -v
uv run python -m unittest discover -s tests -v
```

### Manual Verification

1. Execute the showcase notebook in the `uv` environment:
   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/time_series/time_series_change_detection.ipynb
   ```
2. Visually inspect rendered charts on synthetic shifts and `data/AAPL_sample_data.csv` to verify leakage-free baselines, onset backtracking markers, and segment fits.
