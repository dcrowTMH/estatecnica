# Plan review — 2026-12-19 (Asia/Hong_Kong)

Reviewed all ten plans in `docs/plan`. This file records issues, concrete examples,
and proposed corrections. Items 1–2 have a small code implementation; the
remaining items are agreed follow-up work. Items 3–9 now have focused
implementations; their wider domain plans remain open. Item 10 and the shared
documentation work have been completed.

## 1. Missing-data mechanism claims — implemented in part

**Issue:** An observed association does not identify MAR or exclude MNAR. If
salary is missing more often for younger employees, age explains some
missingness, but high salaries might also be more likely to be withheld within
each age group. Those missing salaries cannot be tested directly.

**Fix:** Report associations with observed columns without a mechanism label.
Use sensitivity analysis for inferential conclusions. Implemented
`missingness_associations` in `tabular/missing.py` with Welch/chi-square tests,
Holm-adjusted p-values, and explicit limitations. A general sensitivity-analysis
workflow remains planned.

## 2. Split-conformal coverage claim — implemented in part

**Issue:** Nominal 90% coverage does not mean every ten-row test set must have
at least nine covered observations. Coverage also requires a calibration set
that was not used to fit or tune the model, with exchangeable future rows.

**Fix:** Use the `ceil((n_cal + 1) * (1 - alpha))` calibration-residual order
statistic; specify marginal coverage under exchangeability. Implemented
`conformal_regression_intervals` in `tabular/uncertainty.py`. Tests verify the
quantile and input boundaries, without a deterministic per-run coverage claim.
The broader regression and tree models remain planned.

## 3. Time-series time coordinates and validation — implemented in part

**Issue:** Seven trading-day observations are not seven calendar days. A
positional Fourier period of seven cannot be labeled a seven-day period;
irregular dates also do not imply a unique next forecast date.

**Fix:** Require an explicit observation or elapsed-time basis, and either a
known frequency or caller-supplied future dates. Add a configurable
train/validation gap when the intended forecasting setup needs one.
Implemented `make_fourier_features` with explicit basis and phase anchor,
`future_time_index` requiring a known/supplied frequency, and
`rolling_origin_folds(..., gap=...)`. Full forecaster integration remains open.

## 4. Fitted detrending coordinate — implemented in part

**Issue:** A trend fitted at positions 0–9 can be incorrectly restarted at 0
when transforming future positions 10–12, creating an artificial residual jump.

**Fix:** Fit and transform using the same explicit time coordinate. Test on a
future chunk whose correct residuals are known. Implemented the sklearn-compatible
`TrendDetrender` using a numeric time column or DatetimeIndex and retaining its
training time origin. Broader feature-transform work remains open.

## 5. Distribution goodness-of-fit and sampling tests — implemented in part

**Issue:** A KS p-value computed as if fitted parameters were prespecified is
miscalibrated. A single Latin-hypercube run need not beat a single Monte Carlo
run by chance.

**Fix:** Use fitted-parameter Monte Carlo goodness-of-fit and compare sampling
accuracy over repeated seeds, with uncertainty; avoid strict single-run wins.
Implemented `probability.fitted_distribution_gof` for selected continuous
families and `probability.compare_sampling_methods` for replicated unit-cube
MC/LHS estimates. Wider distribution, queuing, and simulation features remain
planned.

## 6. Correlated feature importance and selection inference — implemented in part

**Issue:** Permuting `floor_area_m2` may show little importance when
`floor_area_ft2` remains in the model. Selecting predictors and then reporting
ordinary OLS p-values on the same rows understates selection uncertainty.

**Fix:** Warn about correlated predictors and offer grouped permutation.
Use nested validation for predictive performance; use a separate inference
sample or a suitable post-selection inference method for confirmatory claims.
Implemented `grouped_permutation_importance` with an outside-group correlation
flag and `nested_selection_scores` for an estimator containing its selector.
Confirmatory post-selection inference remains planned.

## 7. Experiment design versus post-test inference — implemented in part

**Issue:** Recomputing achieved power from the observed A/B effect adds little
after the test. A Mann–Whitney test does not directly estimate mean lift.

**Fix:** Keep power in pre-experiment design outputs. State each post-test
estimand and report a compatible effect and interval; predefine interim looks
for sequential tests. Implemented `experiments.ab_sample_size`,
`ab_continuous_test` (Welch mean difference or Mann–Whitney probability of
superiority), and a predeclared Bonferroni `sequential_alpha_schedule`.
Broader DOE and bandit functionality remains planned.

## 8. LP versus MILP result contracts — implemented in part

**Issue:** An LP shadow price for one more unit of factory capacity is not a
valid sensitivity measure for an integer decision to open a whole production
line. The proposed SciPy MILP wrapper also needs constraint conversion.

**Fix:** Return duals for supported LP solutions only; return MILP incumbent,
bound, gap, and status separately. Convert named constraints explicitly into
SciPy `LinearConstraint` objects. Implemented `optimization.solve_lp` and
`solve_milp` with these distinct result fields. General modeling builders and
stochastic programming remain planned.

## 9. Regression fit statistics versus held-out metrics — implemented in part

**Issue:** Adjusted R² and AIC describe a fitted model; presenting them as
ordinary test-set metrics is misleading. MAPE is undefined at zero actuals.

**Fix:** Keep fit statistics in the OLS summary. Use RMSE, MAE, and R² for
held-out prediction; define a zero-value policy for MAPE. Implemented
`tabular.fit_ols_summary` and `tabular.regression_metrics`. Wider regression
validation and diagnostics remain planned.

## 10. Change-detection plan drift — corrected

**Issue:** The plan proposes a new `change_detection.py`, but the repo now has
a `change_detection/` package. Its proposed alarm-evaluation signature is also
older than the implemented API.

**Fix:** Update remaining phases against the package's current modules and
event-based evaluation contract before further implementation. Updated the
tracked `change-detection-plan.md` with the existing package and signatures.

## Shared follow-up work

1. Defined a [shared input contract](../specs/input-contract.md) for missing values, column names and order,
   indices, independent/grouped/time-ordered rows, and train/validation/test
   fit boundaries. For example, a DataFrame-to-array transform must not silently
   change the meaning of a later coefficient labeled "feature 3".
2. Replaced machine-specific `file:///Users/...` links in plan Markdown files
   with relative paths and adjusted `.gitignore` to track Markdown plans while
   continuing to ignore non-Markdown scratch files.
