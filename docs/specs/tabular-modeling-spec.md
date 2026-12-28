# Tabular Modeling Domain Spec

Date: 2026-12-15
Status: Implemented initial scope

## Purpose

`estatecnica.tabular` supplies small, composable tools for numeric tabular
classification and clustering. Models and scoring logic live in `src/`, while
notebooks demonstrate how to combine them. Scikit-learn and SciPy are existing
project dependencies.

## Module Roles

| Module | Role |
| --- | --- |
| `classification.py` | Binary hard-margin SVM estimator and model-building functions for multiclass hard-margin SVM, soft-margin SVM, KNN, and logistic regression. |
| `clustering.py` | K-means pipeline builder. |
| `analysis.py` | Classification label and probability metrics, binary threshold scores, classifier comparison, K-means summary, and model-selection score tables. |
| `validation.py` | Stratified classification splits, shared fold rules, per-fold scores, and separate validation-set comparison. |
| `outliers.py` | Numeric outlier flags, reports, tests, and a fitted clipping transformer. |
| `missing.py` | Missingness diagnostics, train-fitted imputers, and imputation comparison inside CV folds. |
| `transforms.py` | Train-fitted power transforms, PCA reports, mixed-type preprocessing, and trend detrending. |
| `ensembles.py` | Tree, random forest, and histogram boosting builders plus tree-depth CV scores. |
| `glm.py` | Binary logit, Poisson, Gamma, and estimated-dispersion NB2 inference summaries. |
| `plotting.py` | Optional selection plots and diagnostics for classification predictions and fitted clusters. |
| `stats_tests.py` | Existing one-sample t-test simulation. |

The public builders and scoring functions are exported from
`estatecnica.tabular`. Plotting functions are imported from
`estatecnica.tabular.plotting`.

## Input Contract

- Model features are a two-dimensional numeric pandas `DataFrame` or NumPy
  array with finite values and no missing observations.
- Classification targets are one-dimensional labels with one label per row.
  String or numeric class labels are supported.
- Split labeled data into training and test sets before fitting or selecting a
  model. Use only training data with `knn_neighbor_scores` and
  `compare_classifiers`.
- Model builders return unfitted scikit-learn `Pipeline` objects. The caller
  invokes `.fit(...)` and `.predict(...)`.
- `StandardScaler` is the default first pipeline step; `scale=False` is
  available on model builders. Scaling is fitted during each training or
  cross-validation fold.

## Hard-Margin SVM

`HardMarginSVM` is a binary estimator with `kernel="linear"` or `"rbf"`.
Its dual minimizes

```text
0.5 * sum_i sum_j alpha_i alpha_j y_i y_j K(x_i, x_j) - sum_i alpha_i
```

subject to `alpha_i >= 0` and `sum_i alpha_i y_i = 0`. There is no finite
upper bound on `alpha_i`, no slack variable, and no `C`. The implementation
checks feasibility with SciPy `linprog`, solves the dual with SciPy SLSQP, then
checks that training functional margins satisfy `y_i f(x_i) >= 1` within
`max(1e-5, 10 * tol)`. This is the exact hard-margin *formulation* solved to
numerical tolerance, not symbolic exact arithmetic.

`make_hard_margin_svm(...)` places the binary estimator in a scikit-learn
`OneVsOneClassifier` and scaling pipeline. Multiclass fitting trains one
hard-margin model per class pair; this is not a joint multiclass optimization.
Each pair must be separable in its selected kernel feature space. Infeasible
data or a failed numerical margin check raises `ValueError`. The solver uses a
dense kernel matrix and is intended for small educational datasets.

`make_svm_classifier(C=1.0, kernel="rbf", gamma="scale")` separately builds a
soft-margin `SVC` pipeline. A large finite `C` must not be described as an
exact hard margin.

## KNN and K-means

`make_knn_classifier(n_neighbors=5, weights="uniform")` builds a scaled
classification pipeline. `knn_neighbor_scores(X, y, neighbors, cv=5)` returns
a pandas `DataFrame` with `n_neighbors`, `train_mean`, `validation_mean`, and
`validation_std`. It uses shuffled stratified cross-validation with a fixed
seed and defaults to balanced accuracy. The caller reviews the validation
curve and evaluates the chosen model once on held-out test data.

`make_kmeans(n_clusters, random_state=42, n_init=10)` builds a scaled K-means
pipeline. Its `cluster_centers_` are in standardized units when scaling is
enabled. `kmeans_cluster_scores(X, cluster_counts)` returns `n_clusters`,
`inertia`, and `silhouette`. Both scores use standardized features. Silhouette
is `NaN` when fitted labels do not define between two and `n_samples - 1`
clusters. The elbow and silhouette values inform a human choice; the API does
not automatically select a cluster count.

## Metrics and Plots

`split_classification_data(X, y, test_size=0.2, validation_size=None)`
returns a `ClassificationSplit` with named training, optional validation, and
test partitions. Sizes are fractions of the full dataset; pandas indices are
preserved. All partitions are stratified. This assumes independent rows, not
time-ordered or grouped observations. If both inputs are pandas objects, their
indices must match in the same order. `stratified_folds(X, y, cv=5)` checks
that each class can support the requested shuffled folds.

`cross_validate_classifier(model, X_train, y_train, cv=5)` returns a row per
fold with training and validation counts, balanced accuracy, and macro F1.
`cv` can also be a scikit-learn splitter; pass `groups` with a group-aware
splitter to keep related rows together. `scoring` accepts a scorer name or a
mapping from output column names to scikit-learn scorers. Integer `cv` retains
the default shuffled stratified folds and rejects `groups`, since those folds
cannot protect group boundaries. The same `cv` and `groups` options apply to
`compare_classifiers` and `knn_neighbor_scores`; the comparison helper also
accepts configurable `scoring`. Caller-supplied time splitters require data
already sorted in the intended order, with classes present in each train fold.
`compare_classifiers_on_validation(models, X_train, y_train, X_validation,
y_validation)` fits clones of each candidate and returns validation metrics or
an explicit failed row. Refit the selected model on combined training and
validation rows, then evaluate once on the untouched test set. With scarce
data, use training-set CV for model selection instead of reserving a separate
validation set. Repeated model changes based on the same validation set can
overfit that set.

`classification_metrics(y_true, y_pred)` returns accuracy, balanced accuracy,
macro F1, sorted labels, and a confusion matrix. It returns values rather than
printing them. `make_logistic_classifier(C=1.0)` returns a scaled logistic
regression pipeline with `predict_proba`. The probability columns follow the
fitted model's `classes_` ordering.

`binary_probability_metrics(y_true, positive_probabilities, positive_label)`
returns ROC AUC, average precision, and log loss for a two-class target. It
requires the caller to pass the probability column for the specified positive
label. `binary_threshold_scores(y_true, positive_probabilities, thresholds,
positive_label)` returns precision, recall, F1, and balanced accuracy for each
candidate threshold. Thresholds are inclusive: a probability greater than or
equal to the threshold predicts the positive class. These tables should use
validation or out-of-fold training probabilities for threshold selection.

`compare_classifiers(models, X, y, cv=5)` performs shuffled stratified
cross-validation on training data and returns mean and standard deviation of
balanced accuracy and macro F1 for each named pipeline. A model that cannot
fit a fold has `status="failed"`, an error message, and `NaN` scores. This is
especially relevant to hard-margin models on overlapping data. Scikit-learn
`GridSearchCV` can search SVM and logistic parameters directly on these
pipelines. A final held-out test set is used once after model and threshold
selection.

`kmeans_cluster_summary(model, X)` returns fitted cluster sizes, proportions,
and centers in original feature units. `plot_knn_neighbor_scores(...)`,
`plot_kmeans_cluster_scores(...)`, and `plot_binary_threshold_scores(...)`
accept their score tables and return Matplotlib axes, with a `show` argument.

## Diagnostic Graphics

Plotting functions accept supplied predictions, scores, fitted models, or
summaries. They do not fit models or choose hyperparameters.

- `plot_confusion_matrix(y_true, y_pred, normalize=None)` plots raw counts;
  `normalize="true"` plots rates within each true-class row. It supports
  multiclass labels.
- `plot_binary_roc_pr(y_true, positive_scores, positive_label)` returns ROC
  and precision–recall axes. Scores may be positive-class probabilities or
  oriented decision scores; higher values must mean more evidence for the
  specified positive class.
- `plot_binary_calibration(y_true, positive_probabilities, positive_label)`
  returns a reliability plot and score histogram. It requires actual
  probabilities in `[0, 1]`, not arbitrary decision scores.
- `plot_cluster_sizes(summary)` reads `kmeans_cluster_summary` output.
- `plot_cluster_silhouette(model, X, max_samples=None)` uses the fitted
  pipeline's scaled feature space. `max_samples` requests a reproducible
  subset that retains each fitted cluster. Pairwise silhouette calculation
  grows quadratically with the number of displayed observations.
- `plot_cluster_scatter(X, labels, centers=None)` requires exactly two
  selected original-unit features. Optional centers use the same two columns
  and ascending cluster-label order. No automatic projection is applied.

All return Matplotlib axes and accept `show=False` for notebook composition or
headless use. Evaluation notebooks place final diagnostic graphics after
model and threshold selection so test outcomes do not drive those choices.

## Outlier Preparation

`outlier_flags(X, method="iqr"|"mad", threshold=None)` returns a Boolean
DataFrame in the original row and column order. `outlier_report` returns each
feature's bounds, count, fraction, and status. IQR defaults to 1.5 times the
interquartile range; MAD defaults to 3.5 times the normal-scaled median absolute
deviation. Zero-spread columns are marked `zero_spread` and are not flagged or
clipped. Inputs must be complete, finite numeric tables; missing-data handling
is separate. `add_outlier_flags` appends Boolean columns for exploratory use
and recalculates bounds on the supplied data.

`OutlierClipper(method="iqr"|"mad")` learns bounds during `fit` and reuses
them during `transform`, preserving DataFrame indices and feature order. Put it
inside a scikit-learn pipeline so every CV fold learns bounds from only its
training rows. Do not use test rows to choose thresholds or delete rows by
default. Compare clipped and original-data models on validation data.

`grubbs_test(series, alpha=0.05)` returns a two-sided single-outlier decision,
candidate position and index, statistic, and critical value.
`generalized_esd_test(series, max_outliers, alpha=0.05)` returns a Boolean mask
in original order plus step statistics and critical values. It requires at
least 15 observations, where NIST calls the approximation reasonably accurate;
results are more reliable with at least 25. Both tests assume approximately
normal independent observations. They do not change or remove the data.
`plot_outlier_boxplot` and `plot_outlier_qq` return Matplotlib axes and accept
`show=False`; the Q–Q plot compares with a normal reference. These univariate
tools are not applied blindly to raw autocorrelated time series.

## Missing-Data Preparation

`missing_summary`, `missing_correlation`, `complete_case_report`, and
`add_missing_indicators` are descriptive helpers. An association between a
missingness flag and an observed column cannot establish MAR or rule out MNAR.

`make_simple_imputer` returns an unfitted scikit-learn `SimpleImputer` for
numeric or categorical columns represented with `np.nan`. `make_tabular_imputer`
combines named numeric and categorical columns, normalizes categorical `None`
values, and returns a pandas DataFrame. Its output orders numeric features
before categorical features. `GroupImputer` learns group and global summaries
on training rows; a new or missing group uses the global fallback.
`make_knn_imputer` scales numeric values for neighbor search, then restores
original units. `make_iterative_imputer` handles the installed scikit-learn
version's experimental import internally.

Fit any learned imputer inside a pipeline on training rows only. For grouped
observations, `compare_imputation_pipelines` requires a caller-supplied
group-aware splitter. A `"passthrough"` candidate supports comparing a
missing-native estimator with imputed alternatives. These prediction helpers
are distinct from the inferential pooling workflow below. The
[missing-data notebook](../../notebooks/showcase/tabular/missing_data_workflow.ipynb)
demonstrates the training and validation boundary.

`pool_multiple_imputation_ols` accepts finite numeric predictors with at
least one missing value and a complete, aligned numeric outcome. It adds the
observed outcome to the stochastic chained imputation model, never imputes
the outcome, fits classical OLS to each completed table, and combines
coefficient estimates and variances using Rubin's rules. Its default is 20
imputations. The result reports each coefficient's within, between, and total
variance, Barnard-Rubin degrees of freedom, pooled interval, p-value, and
fraction of missing information, plus an imputation audit table.
`plot_pooled_ols_intervals` can compare those intervals with complete-case
OLS. The workflow assumes a plausible continuous-variable imputation model
and a defensible missing-data mechanism; its diagnostics cannot establish
MAR or rule out MNAR. Use it for inference on analysis rows, while predictive
imputation remains inside train-fitted validation pipelines. See the
[multiple-imputation notebook](../../notebooks/showcase/tabular/multiple_imputation_ols.ipynb).

`sensitivity_multiple_imputation_ols(X, y, column, deltas)` tests how pooled
OLS conclusions change if the missing values of one numeric predictor are
systematically above or below their baseline imputations. Deltas are additive
in that predictor's original units; the function includes zero automatically,
uses the same stochastic imputation draws for each scenario, and changes only
cells that were missing in the supplied `column`. Other incomplete predictors
keep their baseline imputations. `OlsSensitivityResult.coefficients` contains
one pooled row per delta and term, while `per_imputation` provides an audit
trail. `plot_ols_sensitivity(result, term)` draws estimates and intervals
against delta; a crossing of zero can be inspected as a potential tipping
point. Choose plausible deltas from domain knowledge before interpreting the
results. This post-imputation shift is a limited, one-predictor sensitivity
check, not a fitted MNAR mechanism or a general joint pattern-mixture model.
The outcome must still be complete. See the
[sensitivity notebook](../../notebooks/showcase/tabular/missing_data_sensitivity.ipynb).

`pool_categorical_imputation_ols(X, y, categorical_column, reference=None)`
handles one incomplete binary or multicategory predictor when all other
predictors and the outcome are complete and numeric. It fits a multinomial
logit model to observed categories, conditioned on those numeric predictors
and the observed outcome. Each imputation draws model parameters from an
asymptotic normal approximation and samples missing category values from the
resulting probabilities. The OLS analysis uses the same reference category
and dummy terms in every completed dataset. The result includes pooled
coefficient inference, per-imputation estimates, and counts of imputed levels
per draw. `plot_pooled_ols_intervals` also accepts this result. The default
reference is the first sorted observed level; pass `reference` to set it
explicitly. Adequate observations in each level, model convergence, and a
plausible conditional model are needed. The helper does not impute multiple
incomplete categorical columns, missing numeric predictors, or missing
outcomes. Pooled intervals are for individual dummy coefficients; use the
factor test below for an overall test. See the
[categorical-imputation notebook](../../notebooks/showcase/tabular/categorical_imputation_ols.ipynb).

`pool_mixed_imputation_ols(X, y, categorical_column, reference=None)`
handles one incomplete categorical predictor together with one or more
incomplete numeric predictors. Each chain starts with independent random
samples of observed numeric and categorical values in missing cells. In each
cycle, it draws missing numeric values from Bayesian-ridge posterior predictive
distributions
conditional on the current other predictors, category indicators, and the
complete outcome. It then fits a multinomial logit on observed category rows,
draws its parameters from an asymptotic normal approximation, and samples the
missing categories. After `n_cycles` (default 5), each completed dataset is
fit with the same OLS dummy coding and pooled by Rubin's rules. The result
reports imputed category counts and means of imputed numeric values per draw.
`chain_trace` records the mean and population standard deviation of imputed
numeric cells and the proportion of each imputed category at initialization
(cycle 0) and after every cycle for each chain. Use
`plot_mixed_imputation_trace(result, variable, statistic="mean")` for numeric
traces, or `statistic="proportion"` with a variable such as `"group[B]"` for
categorical traces. Look for drift or chains that remain separated, and rerun
with more cycles when needed. A trace plot cannot prove convergence. This is
an approximate fully conditional workflow. It does not automatically certify
convergence, support multiple incomplete categorical columns, or impute
missing outcomes.
As with the other pooled helpers, use it for inference on analysis rows rather
than predictive cross-validation. See the
[mixed-imputation notebook](../../notebooks/showcase/tabular/mixed_imputation_ols.ipynb).

`pool_multicategorical_imputation_ols(X, y, categorical_columns, references=None)`
extends chained OLS imputation to two or more incomplete categorical
predictors with overlapping missingness; numeric predictors may also be
incomplete. Pass a list of categorical column names and optionally a mapping
such as `references={"group": "A", "tier": "low"}`. Each category model uses
the current values of the other categories, numeric predictors, and complete
outcome. Numeric models use indicator columns for all current categories.
Every OLS fit uses the same dummy terms and reference levels. The result
reports pooled termwise inference, per-imputation category counts by column,
numeric imputed means, and per-cycle traces. Both
`plot_mixed_imputation_trace` and `plot_pooled_ols_intervals` accept it.
Sparse categories or near-perfect prediction may prevent a multinomial model
from fitting; the function raises a column-specific error. Trace plots support
visual stability checks but cannot prove convergence. Missing outcomes,
ordinal-specific models, and joint tests within the builder remain
outside this API; use the separate pooled test below. See the
[multicategorical notebook](../../notebooks/showcase/tabular/multicategorical_imputation_ols.ipynb).

All pooled OLS results retain `per_imputation_covariance`, a tuple of full
coefficient covariance matrices in imputation order. `fit_ols_summary` also
returns the fitted covariance matrix. `pooled_ols_wald_test(result, terms)`
uses the D1 pooled Wald approximation to jointly test that the chosen
coefficients are zero. `test_pooled_categorical_factor(result, column)`
selects every nonreference dummy for one categorical column. For example,
with `tier` levels low, mid, and high, it tests the mid and high coefficients
together against zero, not each one separately. `PooledWaldResult` reports
the F statistic, numerator and denominator degrees of freedom, p-value,
and relative increase in variance due to missingness. The D1 test uses a
large-sample F approximation; sparse levels, singular covariance, or an
unstable imputation model can invalidate it. It does not replace checks of
imputation-model adequacy or provide causal interpretation.

`pool_missing_outcome_ols(X, y, analysis=..., auxiliary=None)` handles a
continuous numeric outcome with missing values and numeric predictors that
may also be incomplete. It jointly imputes predictors and outcome with
stochastic chained regression. Complete numeric `auxiliary` columns enter the
imputation model but never the OLS analysis model. The caller must choose:

- `analysis="include_imputed"`: fit OLS on all rows of every completed dataset.
- `analysis="observed_only"`: impute the outcome to help complete predictors,
  then fit OLS only on rows whose outcome was originally observed (multiple
  imputation then deletion, or MID).

The result reports original outcome missingness, analyzed row count, the
imputed-outcome mean and standard deviation per draw, pooled coefficients,
and full per-imputation covariance matrices. If predictors are complete,
`observed_only` gives the same coefficient estimates as complete-case OLS.
With strong outcome-related auxiliary variables, excluding imputed-outcome
rows can discard useful information; the analysis choice depends on the
inferential goal and the missingness assumptions. Neither policy identifies
MNAR or automatically validates the imputation model. This helper does not
impute categorical predictors or support longitudinal outcome models. See the
[missing-outcome notebook](../../notebooks/showcase/tabular/missing_outcome_ols.ipynb).

`sensitivity_missing_outcome_ols(X, y, deltas, auxiliary=None)` repeats the
all-row pooled OLS analysis after adding each delta only to outcome values
that were originally missing. Deltas are in the outcome's original units;
zero is included automatically, and all scenarios reuse identical stochastic
imputation draws. `OutcomeSensitivityResult.coefficients` reports pooled
estimates and intervals by delta and term, with a per-imputation audit table.
`plot_outcome_sensitivity(result, term)` shows how one coefficient and its
interval move across the specified shifts. Specify plausible deltas from
domain knowledge before interpreting any crossing or tipping point. This
post-imputation controlled shift does not estimate the true missingness
mechanism. It always analyzes imputed-outcome rows: under the `observed_only`
policy, a shift applied after imputation would have no direct effect on OLS.
See the [outcome-sensitivity notebook](../../notebooks/showcase/tabular/missing_outcome_sensitivity.ipynb).

## Feature Transformation and PCA

`skewness_report` describes numeric columns without automatically selecting a
transform. `make_power_transformer(method="yeo-johnson")` accepts negative or
positive complete numeric data. `method="box-cox"` checks for strictly
positive values at both fit and transform time. `Log1pTransformer` checks its
domain and supports `inverse_transform`. Impute before a power transform if
values are missing. Fit the imputer and transform within each training fold.

`make_pca_pipeline(n_components=0.95, scale=True)` scales numeric features by
default and names components `PC1`, `PC2`, etc. `pca_summary` returns explained
variance, cumulative variance, loadings in the PCA input space, scores,
Hotelling T², and squared reconstruction error in original feature units.
The latter is scale-sensitive: a large-unit feature can dominate the error.
The summary uses a fitted pipeline and never refits it on validation rows.
`plot_pca_variance`, `plot_pca_biplot`, and `plot_transform_comparison` return
axes and accept `show=False`.

`make_tabular_preprocessor(numeric_features, categorical_features)` composes
median/mode imputation, numeric scaling, and one-hot encoding in a
`ColumnTransformer`. Unknown validation categories produce all-zero encoding
for that feature. Numeric output features precede encoded categorical
features. Use it as a pipeline step before a classifier or regressor; it fits
statistics and categories on training rows only. See the
[data preparation notebook](../../notebooks/showcase/tabular/data_preparation_pca.ipynb).

## Linear Regression

`make_linear_regression(scale=True)` returns an unfitted numeric scikit-learn
pipeline. Scaling is learned on training rows in every CV fold. For missing or
categorical features, compose `make_tabular_preprocessor` before its model step.

`split_regression_data` randomly partitions independent rows. Its test and
validation sizes refer to fractions of the full data, and pandas indices are
preserved. For grouped or ordered observations, supply a suitable splitter to
`cross_validate_regressor`; integer `cv` uses shuffled K-fold and rejects
groups. `compare_regressors` summarizes CV folds, while
`compare_regressors_on_validation` fits fresh clones on training rows and
scores an explicit validation set. Use the test partition once after selection.

`fit_ols_summary` preserves the classical OLS covariance default. Optional
`cov_type="HC3"` gives heteroskedasticity-robust intervals. `"HAC"` requires
`cov_kwds={"maxlags": ...}` and rows already in meaningful sequential order.
Its VIF values screen collinearity; the intercept has no VIF. The summary
requires a full-rank numeric design with finite aligned pandas inputs.
`ols_influence_diagnostics` returns leverage, studentized residuals, Cook's D,
and screening flags, while `ols_assumption_tests` reports Breusch–Pagan,
Jarque–Bera, Durbin–Watson, and condition number. These are diagnostics, not
proof that OLS assumptions hold. `regression_metrics` adds sMAPE and maximum
error; adjusted R² is returned only when `n_features` is given. The three
regression plots accept `show=False` and return axes. See the
[regression notebook](../../notebooks/showcase/tabular/basic_regression.ipynb).

## Regularized Regression

`make_ridge_regressor`, `make_lasso_regressor`, and
`make_elasticnet_regressor` return unfitted numeric pipelines with
`StandardScaler` by default. The penalty acts on the scaled feature values;
`scale=False` is explicit. Missing and categorical data require a preprocessing
step fitted inside each training fold.

`regularization_path_scores(X, y, model, alphas, cv)` accepts a complete,
finite numeric DataFrame and returns CV RMSE per penalty, a coefficient path,
`best_alpha`, and `alpha_1se`. The latter is the largest tested penalty whose
mean validation RMSE is within one standard error of the minimum. Coefficients
are fitted on all rows supplied to this helper for description; they are not
post-selection confidence intervals or p-values. Use training rows for this
helper, compare candidate pipelines on a separate validation set, and score
the selected model on the untouched test set. The coefficient plot shows
coefficients in the model-input scale, which is standardized by default. See
the [regularized regression notebook](../../notebooks/showcase/tabular/variable_selection_regularization.ipynb).

## Tree and Ensemble Models

`make_decision_tree_regressor` / `classifier`, `make_random_forest_regressor`
/ `classifier`, and `make_hist_gbdt_regressor` / `classifier` return unfitted
pipelines with a `model` step. They do not scale features. Tree builders expose
`max_depth`, `min_samples_leaf`, and `ccp_alpha`; forest builders expose tree
count, feature sampling, and optional out-of-bag scoring. Out-of-bag scores
are supplementary diagnostics, not a substitute for validation and test rows.

Histogram gradient boosting accepts numeric NaNs directly. Other estimators
may need imputation fitted within each training fold. `tree_depth_scores`
reuses the same CV folds for each candidate depth, reports positive RMSE for
regression (lower is better) or balanced accuracy for classification (higher
is better), and accepts a caller-supplied splitter for grouped observations.
It should receive training rows only. `plot_tree_depth_scores` shows the
training and validation curves. For interpretation, evaluate a fitted model
before calling `grouped_permutation_importance` on separate validation rows;
correlated predictors can split or hide individual importance. See the
[tree and ensemble notebook](../../notebooks/showcase/tabular/advanced_regression_trees.ipynb).

## Generalized Linear Model Inference

`fit_logit_summary` fits a binary 0/1 response and returns log-odds
coefficients, odds ratios, confidence intervals, McFadden pseudo-R², fitted
probabilities, and response residuals. `fit_glm_summary` fits nonnegative
integer Poisson counts or strictly positive Gamma outcomes. Both use a log
link, so exponentiated coefficients are multiplicative mean ratios. A Poisson
exposure must be positive and aligned with `X` and `y`; a supplied offset is
already on the log scale. Both are fixed at coefficient one in the predictor.

The default covariance is classical for binary logit and HC3 for Poisson and
Gamma. HC0, HC1, and HC3 are optional. Poisson `overdispersed` flags a Pearson
chi-square / residual-df ratio above 1.5 as a screening heuristic; it does not
establish a distribution or select a replacement model. `plot_glm_coefficient_intervals`
shows exponentiated intervals on a log axis by default. These functions return
training-fit inference, while predictive classifier evaluation belongs to
the validation helpers. Use finite, aligned, full-rank numeric predictors and
handle missing data before fitting. See the
[GLM inference notebook](../../notebooks/showcase/tabular/glm_inference.ipynb).

`fit_negative_binomial_summary` fits NB2 counts with variance
`mu + dispersion_alpha * mu**2`. Unlike the GLM Negative Binomial family with
a fixed dispersion input, this helper estimates `dispersion_alpha` from the
data. Its coefficient table excludes that dispersion parameter, so
`exp_estimate` and exponentiated intervals are incidence-rate ratios for
predictors only. The result reports the dispersion estimate, its approximate
Wald interval, log likelihood, AIC, fitted means, and response residuals.
Exposure and offset follow the Poisson input contract. Failed or unidentified
fits raise an error. `plot_glm_coefficient_intervals` accepts this summary too.
`predict_count_mean` accepts a Poisson or NB2 summary and new feature rows;
new-row exposure or offset must be supplied again because it is not inferred
from the training data. The function preserves the new rows' pandas index.

Compare Poisson and NB2 AIC only when they use the same outcome rows,
predictors, and exposure or offset. A lower training AIC helps compare their
likelihood fit but is not a held-out performance estimate. Compare predicted
means on separate validation rows with the same metric too. See the
[count-model notebook](../../notebooks/showcase/tabular/negative_binomial_counts.ipynb).

## Verification and Examples

- Tests: `tests/tabular/test_classification.py`, `test_clustering.py`,
  `test_plotting.py`, and the existing `test_stats_tests.py`.
- Showcases: `notebooks/showcase/tabular/classification_svm_knn.ipynb` and
  `notebooks/showcase/tabular/clustering_kmeans.ipynb`, plus
  `notebooks/showcase/tabular/classification_evaluation.ipynb` for model and
  threshold selection and final graphics.
- Run the full suite with `uv run python -m unittest discover -s tests`.
- Execute showcase notebooks using the repository's `uv` environment.

## Initial Scope Limits

The classifier builders still expect complete numeric features at their model
step. Incomplete and mixed-type inputs can be handled by composing the new
imputers with categorical encoding before that step. A package-level
hyperparameter search abstraction and large-data hard-margin solvers remain
future work. The evaluation notebook uses scikit-learn's parameter and
threshold search tools directly.
