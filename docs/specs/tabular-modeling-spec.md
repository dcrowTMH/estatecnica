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
| `plotting.py` | Optional plots of KNN, K-means, and threshold score tables. |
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

## Verification and Examples

- Tests: `tests/tabular/test_classification.py`, `test_clustering.py`,
  `test_plotting.py`, and the existing `test_stats_tests.py`.
- Showcases: `notebooks/showcase/tabular/classification_svm_knn.ipynb` and
  `notebooks/showcase/tabular/clustering_kmeans.ipynb`, plus
  `notebooks/showcase/tabular/classification_evaluation.ipynb` for model and
  threshold selection.
- Run the full suite with `uv run python -m unittest discover -s tests`.
- Execute showcase notebooks using the repository's `uv` environment.

## Initial Scope Limits

The first release expects complete numeric features. Categorical encoding,
missing-value imputation, a package-level hyperparameter search abstraction,
and large-data hard-margin solvers can be added as separate, tested units when
needed. The evaluation notebook uses scikit-learn's parameter and threshold
search tools directly.
