# estatecnica

This repository is my statistical analysis toolkit for exploring data, testing ideas,
and building reusable helpers for future work. It currently covers statistical
tests, time-series analysis, simulation, lightweight forecasting, classification,
and clustering workflows.

The codebase is being refactored from notebook-oriented exploration into a cleaner
package structure so the utilities are easier to maintain, extend, and reuse.

`time_series` provides analysis and forecasting helpers. `tabular` provides
numeric inference, classification, and clustering workflows. `categorical`
provides contingency and proportion tests. `core` contains shared inference
result types and input checks. The older statistics notebooks remain
exploratory examples.

The notebooks are mainly used as showcase material and as reminders of how the
features should be used.

Sequential time-series monitoring includes baseline-fitted mean CUSUM and
EWMA charts. `cusum_detect` and `ewma_chart` accept separate historical
baseline and later monitoring Series. Both require at least 30 baseline
observations by default (`min_baseline_size` is adjustable). Use
`baseline_diagnostics` to inspect trend and autocorrelation, and
`calibrate_cusum_limit` to choose a CUSUM threshold `h` for a specified
monitoring horizon and target false-signal probability. Calibration simulates
independent Gaussian in-control data, so the estimated probability depends on
those assumptions. `k` controls how quickly the running CUSUM accumulates; `h` is
the alarm threshold. `CusumMonitor` and `EwmaMonitor` preserve state for
sequential `update(timestamp, value)` calls. Results expose timestamped traces,
alarmed rows, and distinct alarm events. `evaluate_online_alarms` counts false
alarm events and reports detection delay in observations and elapsed time
against a known synthetic change. See the
[change detection notebook](notebooks/showcase/time_series/change_detection.ipynb).
These first detectors assume independent observations and hold their baseline
parameters fixed. Residual monitoring and offline segmentation are planned
separately.

For tabular data, `missingness_associations(X, target_col)` reports exploratory
tests between a column's missingness and other observed columns; it cannot
identify MAR or rule out MNAR. `missing_summary`, `missing_correlation`, and
`complete_case_report` describe incomplete tables. Train-fitted simple,
group, scaled KNN, iterative, and mixed-type imputers are available under
`estatecnica.tabular`; fit them inside a pipeline before a model that rejects
missing values. `compare_imputation_pipelines` evaluates candidate imputers
within each CV fold. The [missing-data notebook](notebooks/showcase/tabular/missing_data_workflow.ipynb)
shows a train/validation workflow. For time series,
`fill_time_series_gaps` uses past values by default and requires an explicit
option for interpolation that looks into the future.
For numeric OLS inference with incomplete predictors and a complete outcome,
`pool_multiple_imputation_ols` combines stochastic imputations with Rubin's
rules and reports pooled intervals. The [multiple-imputation notebook](notebooks/showcase/tabular/multiple_imputation_ols.ipynb)
compares it with complete-case OLS; this workflow does not identify a missingness
mechanism or replace predictive train/validation pipelines.

`conformal_regression_intervals(fitted_model,
X_cal, y_cal, X_test, alpha=0.1)` returns split-conformal regression intervals.
Fit the model without calibration or test rows; marginal coverage requires
exchangeable calibration and future observations. The
[dated plan review](docs/plan/2026-12-19-plan-review.md) records remaining
follow-up work.

Time-coordinate helpers include `make_fourier_features` (explicit elapsed-time
or observation-period basis), `future_time_index` (requires a known or supplied
frequency), and `rolling_origin_folds` (optional training/validation gap).
`TrendDetrender` fits a trend against a numeric time column or DatetimeIndex
and uses that same coordinate when transforming future chunks.

`estatecnica.probability.fitted_distribution_gof` calibrates a continuous
distribution test by refitting parameters in Monte Carlo samples;
`compare_sampling_methods` reports repeated MC and Latin-hypercube integration
errors without requiring either method to win every repetition. In tabular
workflows, `grouped_permutation_importance` can shuffle correlated predictors
together, while `nested_selection_scores` evaluates feature selection and
tuning inside each outer validation fold. These are predictive diagnostics,
not post-selection coefficient inference.

`estatecnica.experiments` separates pre-experiment sample-size planning from
post-experiment Welch mean differences and Mann–Whitney probability of
superiority. Its fixed-look alpha schedule uses a conservative Bonferroni
threshold and requires all looks to be declared in advance.
`estatecnica.optimization.solve_lp` returns LP right-hand-side marginals;
`solve_milp` returns the integer solution, bound, and gap without LP duals.
`fit_ols_summary` reports training-fit statistics, while
`regression_metrics` reports held-out RMSE, MAE, R², and MAPE under an explicit
zero-actual policy. See the [shared input contract](docs/specs/input-contract.md)
for data and validation boundaries.

For linear regression, `make_linear_regression` keeps numeric scaling inside
each training fold. `split_regression_data` creates train, optional validation,
and test partitions; `cross_validate_regressor`, `compare_regressors`, and
`compare_regressors_on_validation` support model selection before evaluating
the untouched test set. `fit_ols_summary` supports HC3 and explicitly ordered
HAC covariance, VIF, and coefficient intervals for inference. See the
[regression notebook](notebooks/showcase/tabular/basic_regression.ipynb).

`make_ridge_regressor`, `make_lasso_regressor`, and
`make_elasticnet_regressor` fit scaling inside each training fold.
`regularization_path_scores` compares candidate penalties by training-only
cross-validation and reports both the minimum-RMSE and one-standard-error
choices. The [regularized regression notebook](notebooks/showcase/tabular/variable_selection_regularization.ipynb)
compares tuned candidates with OLS on a separate validation set, then scores
the selected model on test rows.

`make_decision_tree_*`, `make_random_forest_*`, and `make_hist_gbdt_*`
provide nonlinear regression and classification baselines without scaling.
`tree_depth_scores` compares tree complexity using training-only CV; the
[tree and ensemble notebook](notebooks/showcase/tabular/advanced_regression_trees.ipynb)
uses separate validation and test rows. Histogram gradient boosting handles
numeric missing values directly; impute before using a model that requires
complete inputs.

`fit_logit_summary` reports binary odds ratios and intervals, while
`fit_glm_summary` fits Poisson counts/rates or positive Gamma outcomes with a
log link. Poisson models can take aligned exposure or log-scale offset rows;
the Pearson dispersion ratio is a diagnostic, not an automatic model switch.
See the [GLM inference notebook](notebooks/showcase/tabular/glm_inference.ipynb).

`fit_negative_binomial_summary` estimates NB2 dispersion for count data with
optional exposure or log offset, and reports incidence-rate ratios.
`predict_count_mean` evaluates Poisson or NB2 means on new rows with their
own exposure or offset. The
[count-model notebook](notebooks/showcase/tabular/negative_binomial_counts.ipynb)
compares Poisson and NB2 fits on the same training rows.

Notebook layout:

- `notebooks/showcase/time_series/` for time-series walkthroughs
- `notebooks/showcase/tabular/` for classification and clustering walkthroughs
- `notebooks/showcase/statistics/` for statistical testing examples
- `notebooks/experiments/` for exploratory work

The [tabular modeling spec](docs/specs/tabular-modeling-spec.md) describes the
model API. The [notebook authoring guide](docs/specs/tabular-notebook-agent-guide.md)
provides code patterns for people and AI agents writing new Jupyter examples.

The [outlier workflow](notebooks/showcase/tabular/outlier_workflow.ipynb) shows
box and normal Q–Q plots, IQR and MAD flag reports, Grubbs and generalized ESD
tests, and train-fitted clipping inside classification cross-validation. Flags
prompt investigation; the helpers do not delete observations. Grubbs and ESD
require approximately normal, independent observations. The fitted clipper
learns bounds only from training data.

The [data preparation notebook](notebooks/showcase/tabular/data_preparation_pca.ipynb)
shows train-fitted power transforms, scaled PCA, and a mixed-type imputation,
scaling, and encoding pipeline. `make_power_transformer` uses Yeo–Johnson by
default; Box–Cox requires strictly positive inputs. `pca_summary` reports
explained variance, loadings, component scores, Hotelling T², and squared
reconstruction error. These are descriptive diagnostics; fit the transforms
on training rows before using them on validation or test rows.

Numeric inference helpers include Welch's two-sample t-test, Mann–Whitney,
Welch ANOVA, Friedman, post-hoc group comparisons, bootstrap intervals, and
ECDF bands. Categorical helpers include exact binomial, two-proportion,
chi-square, Fisher, McNemar, and Cochran's Q tests. Tests return structured
results with statistics, p-values, sample sizes, and effect or interval
estimates where defined. Inputs must be finite; paired pandas Series must
have matching indices. Missing values require an explicit preprocessing
decision. See the [inference notebook](notebooks/showcase/statistics/parametric_vs_nonparametric.ipynb)
and [implementation plan](docs/plan/parametric-nonparametric-plan.md).

For example, compare independent groups using distinct estimands:

```python
from estatecnica.tabular import mann_whitney_test, two_sample_ttest

group_a = [2, 3, 4, 5, 6]
group_b = [1, 2, 3, 4, 5]
welch = two_sample_ttest(group_a, group_b)
rank = mann_whitney_test(group_a, group_b, seed=42)
print(welch.ci_estimand, welch.ci_lower, welch.ci_upper)  # mean_difference
print(rank.effect_size, rank.details["cliffs_delta"])  # probability of superiority
```

`mann_whitney_test` uses independent percentile bootstrap samples for its
probability-of-superiority interval. `wilcoxon_signed_rank_test` resamples
paired differences for a Hodges–Lehmann pseudomedian interval and reports a
rank-biserial effect in `details`. Signed-rank inference assumes a symmetric
distribution of paired differences; `sign_test` does not require that
symmetry. These bootstrap intervals are approximate and seeded for
reproducibility. One-sample proportions offer `method="exact"` (default) or
`method="ztest"`; their reported interval uses the Wilson score method. See
the [inference API guide](docs/specs/inference-guide.md) for paired, multi-group,
categorical, and simulation examples.

## Environment

This repository uses `uv` for dependency and environment management.
`pyproject.toml` declares dependencies, and `uv.lock` records the resolved
environment. Install from these files with `uv sync`.

Common commands:

```bash
uv sync
uv run jupyter lab
uv run python -m unittest discover -s tests -v
```

## Tabular Statistics Example

```python
from estatecnica.tabular import simulate_one_sample_ttest

results = simulate_one_sample_ttest(
    sample_size=30,
    population_mean=0,
    sample_mean=2,
    n_simulations=1000,
    seed=42,
)
estimated_power = results["Reject Null"].mean()
```

The helper draws normal samples, performs a two-sided t-test for each sample,
and returns a DataFrame. The default significance level is 0.05.

## Classification and Clustering Quick Start

```python
from estatecnica.tabular import (
    classification_metrics,
    compare_classifiers,
    kmeans_cluster_summary,
    make_hard_margin_svm,
    make_knn_classifier,
    make_kmeans,
    make_logistic_classifier,
    make_svm_classifier,
)

# X_train and X_test contain numeric, finite features; y_train has class labels.
hard = make_hard_margin_svm(kernel="rbf").fit(X_train, y_train)
soft = make_svm_classifier(C=1.0).fit(X_train, y_train)
knn = make_knn_classifier(n_neighbors=5).fit(X_train, y_train)
logistic = make_logistic_classifier().fit(X_train, y_train)
summary = classification_metrics(y_test, knn.predict(X_test))

clusters = make_kmeans(n_clusters=3, random_state=42).fit(X_train)
cluster_labels = clusters.predict(X_train)
cluster_profile = kmeans_cluster_summary(clusters, X_train)
```

Model builders return scikit-learn pipelines. Scaling is fitted inside each
pipeline. Hard-margin SVM solves the linear or RBF dual with no `C` or slack
variables. Multiclass predictions use one-versus-one binary models; each class
pair must be separable in the chosen kernel feature space. The numerical solver
checks training margins to a documented tolerance and raises `ValueError` if
fitting cannot satisfy them. The dense kernel matrix suits small datasets.

`knn_neighbor_scores` returns stratified cross-validation scores for candidate
neighbor counts; use training data only and reserve a test set for final
evaluation. `kmeans_cluster_scores` returns inertia and silhouette scores for
candidate cluster counts. The optional plots live in `estatecnica.tabular.plotting`.
Silhouette is undefined for one cluster or one cluster per observation. K-means
centers are in standardized units by default; use the pipeline's scaler to
convert them back to original units.

`compare_classifiers` returns training-set cross-validation scores for a named
set of models and reports failed fits explicitly. Logistic regression provides
class probabilities; `binary_probability_metrics` evaluates those probabilities,
while `binary_threshold_scores` shows how binary label metrics change with the
positive-class threshold. Select a threshold using training or validation data,
then evaluate once on a held-out test set. The
`notebooks/showcase/tabular/classification_evaluation.ipynb` example demonstrates
the full workflow, including scikit-learn parameter search and threshold tuning.

For independent classification rows, `split_classification_data` makes a
reproducible stratified train/test split or an optional train/validation/test
split. `cross_validate_classifier` returns one row of balanced accuracy and
macro F1 per training fold. `compare_classifiers_on_validation` fits fresh
copies of named models on training data and scores them on a separate validation
set. The [validation showcase](notebooks/showcase/tabular/classification_validation.ipynb)
refits the chosen model on training plus validation data before one final test.
With less data, use CV on the training portion for model selection and keep
only a test set aside. These random splits assume independent rows; ordered
time-series data needs chronological splitting.

The CV helpers also accept a scikit-learn splitter as `cv`, an optional
`groups` array for group-aware splitters, and a scorer name or named scorer
mapping as `scoring`. For example, pass `GroupKFold(n_splits=5)` with customer
IDs as `groups` to keep each customer in one fold. The split helper checks that
pandas feature and target indices match in the same order. The random split
helper remains for independent classification rows; use a chronological split
before passing time-ordered data to a suitable CV splitter.

`estatecnica.tabular.plotting` also provides diagnostic graphics from already
computed predictions and fitted clusters: a count or row-normalized confusion
matrix, binary ROC and precision–recall curves, a probability calibration view,
cluster sizes, per-observation silhouette values, and a two-feature cluster
scatter plot. The silhouette plot accepts `max_samples` to limit pairwise
distance work. Plotting does not fit models or choose parameters; use final
evaluation plots to describe results after selection.

## Time-Series Quick Start

### Load the toolkit

```python
import pandas as pd

from estatecnica.time_series import TimeSeriesAnalyzer, TimeSeriesForecaster
from estatecnica.time_series.simulation import ARIMASimulator
```

### Analyze a dated series

```python
df = pd.read_csv("data/AAPL_sample_data.csv")

analyzer = TimeSeriesAnalyzer(
    df,
    date_column="date",
    value_column="close_p",
)

analyzer.basic_statistics()
analyzer.visual_inspection()
analyzer.plot_periodogram()
analyzer.autocorrelation_analysis(find_pq=True)
```

### Visualization examples

```python
# exploration
analyzer.visual_inspection()
analyzer.plot_time_and_lag()
analyzer.plot_time_trend()
analyzer.plot_lag_regression()

# seasonality and calendar patterns
analyzer.seasonal_plot()
analyzer.seasonal_plot(period="year", freq="dayofyear")
analyzer.plot_day_of_week_pattern()
analyzer.plot_month_pattern()
analyzer.plot_week_of_year_pattern()

# correlation and frequency views
analyzer.plot_periodogram()
analyzer.frequency_domain_analysis()
analyzer.autocorrelation_analysis(find_pq=True)

# trend projection
analyzer.trend_analysis(window_size=60, polynomial_order=2)
```

### Run baseline forecasts

```python
forecaster = TimeSeriesForecaster(
    df,
    date_column="date",
    value_column="close_p",
)

results = forecaster.baseline_forecasts()
results["naive"].rmse
results["drift"].rmse

forecaster.plot_pred_basic("naive")
forecaster.plot_pred_basic("season_naive")
forecaster.plot_pred_basic("recent_drift")
```

### Generate synthetic time-series data

```python
simulator = ARIMASimulator(start_date="2024-01-01", n_samples=180, seed=42)
simulated = simulator.generate_arima_data(d=1, p_coeffs=(0.6,), q_coeffs=(0.3,))

analyzer = TimeSeriesAnalyzer(simulated, date_column="date", value_column="value")
analyzer.frequency_domain_analysis()
```

### Run a specific test module

```bash
uv run python -m unittest tests.time_series.test_stats_tests
uv run python -m unittest tests.time_series.test_simulation
```
