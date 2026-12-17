# Notebook Authoring Guide for AI Agents: Tabular Models

Date: 2026-12-15
Audience: an AI agent writing Jupyter notebook code that uses `estatecnica`.

## Read First

Use the implemented package API. The authoritative behavior is in
`src/estatecnica/tabular/`; the companion design contract is
`docs/specs/tabular-modeling-spec.md`. Existing working examples are in
`notebooks/showcase/tabular/`. Run notebooks in the repository environment:

```bash
uv sync
uv run jupyter lab
```

Keep reusable model, scoring, and plotting logic in the package. Notebook cells
should load or generate data, call package functions, inspect returned results,
and explain their interpretation. Do not add a `sys.path` workaround or copy
the hard-margin solver into a notebook.

## API Map

```python
from estatecnica.tabular import (
    binary_probability_metrics,
    binary_threshold_scores,
    classification_metrics,
    compare_classifiers,
    compare_classifiers_on_validation,
    cross_validate_classifier,
    kmeans_cluster_scores,
    kmeans_cluster_summary,
    knn_neighbor_scores,
    make_hard_margin_svm,
    make_kmeans,
    make_knn_classifier,
    make_logistic_classifier,
    make_svm_classifier,
    OutlierClipper,
    outlier_flags,
    outlier_report,
    grubbs_test,
    generalized_esd_test,
    add_outlier_flags,
    split_classification_data,
)
from estatecnica.tabular.plotting import (
    plot_binary_calibration,
    plot_binary_roc_pr,
    plot_binary_threshold_scores,
    plot_cluster_scatter,
    plot_cluster_silhouette,
    plot_cluster_sizes,
    plot_confusion_matrix,
    plot_kmeans_cluster_scores,
    plot_knn_neighbor_scores,
    plot_outlier_boxplot,
    plot_outlier_qq,
)
```

All five `make_*` functions return unfitted scikit-learn pipelines. Features
should be a complete, finite, numeric two-dimensional table. Classification
labels should be one-dimensional and aligned with the feature rows.

## Outlier Inspection Pattern

Use box and normal Q–Q plots to inspect a numeric feature. IQR and MAD report
candidate values without changing them. Grubbs tests one extreme and
generalized ESD tests up to a chosen maximum only when an approximately normal,
independent sample is plausible. Do not automatically delete flagged rows.

```python
import pandas as pd

measurements = pd.Series([1.0, 1.2, 0.9, 1.1, 1.0, 4.5], name="reading")
plot_outlier_boxplot(measurements)
plot_outlier_qq(measurements)
display(outlier_report(measurements.to_frame(), method="iqr"))
display(outlier_flags(measurements.to_frame(), method="mad"))
display(add_outlier_flags(measurements.to_frame()))
print(grubbs_test(measurements))
```

For generalized ESD, pass at least 15 observations and an explicit
`max_outliers`; inspect its `mask` and `steps` results. For model preparation,
put `OutlierClipper` inside a pipeline before the classifier so it fits anew
inside every CV training fold. `add_outlier_flags` is exploratory and computes
bounds from the data passed to it, so do not call it on a held-out test set to
construct prediction features. The complete example is
`notebooks/showcase/tabular/outlier_workflow.ipynb`.

## Classification Notebook Pattern

Separate a test set before choosing a model. Keep the scaler in the returned
pipeline, so it fits only training data. The KNN score function performs
stratified cross-validation on the data you pass it; pass `X_train, y_train`.

```python
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=60, centers=3, cluster_std=0.4, random_state=7)
split = split_classification_data(X, y, test_size=0.25)
X_train, X_test = split.X_train, split.X_test
y_train, y_test = split.y_train, split.y_test

neighbor_scores = knn_neighbor_scores(
    X_train, y_train, neighbors=[1, 3, 5, 7], cv=3
)
display(neighbor_scores)
plot_knn_neighbor_scores(neighbor_scores)

chosen_k = int(
    neighbor_scores.loc[neighbor_scores["validation_mean"].idxmax(), "n_neighbors"]
)
knn = make_knn_classifier(n_neighbors=chosen_k).fit(X_train, y_train)
results = classification_metrics(y_test, knn.predict(X_test))
display(results)
```

`classification_metrics` returns `accuracy`, `balanced_accuracy`, `macro_f1`,
`labels`, and `confusion_matrix`. The score table returns `n_neighbors`,
`train_mean`, `validation_mean`, and `validation_std`. Its plot is a validation
curve, not a K-means inertia elbow. A maximum validation score is an example
selection rule; discuss score variability and neighboring values in analysis.

## Separate Validation Set Pattern

Use this when there are enough independent rows for three partitions. Both
size arguments are fractions of the full dataset. Compare candidates on the
validation set, then refit the selected model on training plus validation data
and evaluate the test set once. For smaller datasets, use the training-set CV
pattern above instead. A time-ordered dataset needs chronological splitting.

```python
import numpy as np
from sklearn.base import clone

split = split_classification_data(
    X, y, test_size=0.2, validation_size=0.2
)
models = {
    "knn": make_knn_classifier(3),
    "logistic": make_logistic_classifier(),
}
fold_scores = cross_validate_classifier(
    models["logistic"], split.X_train, split.y_train, cv=3
)
validation_scores = compare_classifiers_on_validation(
    models, split.X_train, split.y_train,
    split.X_validation, split.y_validation,
)
display(fold_scores, validation_scores)
chosen_name = validation_scores.loc[
    validation_scores["balanced_accuracy"].idxmax(), "model"
]
X_development = np.concatenate([split.X_train, split.X_validation])
y_development = np.concatenate([split.y_train, split.y_validation])
chosen = clone(models[chosen_name]).fit(X_development, y_development)
display(classification_metrics(split.y_test, chosen.predict(split.X_test)))
```

For related observations, pass a group-aware scikit-learn splitter and matching
group IDs to the CV helpers. A named scoring mapping determines result columns:

```python
from sklearn.model_selection import GroupKFold

# Example: each of 60 observations belongs to one of 20 independent groups.
groups = np.repeat(np.arange(20), 3)
group_scores = cross_validate_classifier(
    make_logistic_classifier(), X, y,
    cv=GroupKFold(n_splits=3), groups=groups,
    scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
)
display(group_scores)
```

The group IDs above illustrate the API only when `X` has 60 rows. For ordered
time data, sort rows first, hold out later observations chronologically, and
pass an appropriate time splitter for CV. Do not use the random split helper
for grouped or time-ordered rows.

## Model Comparison and Binary Probability Pattern

The full example is `notebooks/showcase/tabular/classification_evaluation.ipynb`.
Split data first, compare models on training folds, tune parameters and any
binary threshold on training data, then report held-out test results. Hard
margin may fail on overlapping folds; `compare_classifiers` records that as a
failed row with an error rather than a numeric score. This example uses
logistic regression to demonstrate class probabilities and threshold choice.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    StratifiedKFold, TunedThresholdClassifierCV, cross_val_predict,
    train_test_split,
)

X_binary, y_binary = make_classification(
    n_samples=120, n_features=4, n_informative=3, n_redundant=0,
    weights=[0.75, 0.25], random_state=42,
)
X_train_binary, X_test_binary, y_train_binary, y_test_binary = train_test_split(
    X_binary, y_binary, test_size=0.25, stratify=y_binary, random_state=42
)
models = {
    "logistic": make_logistic_classifier(),
    "soft_svm": make_svm_classifier(),
    "knn": make_knn_classifier(5),
    "hard_margin": make_hard_margin_svm(kernel="linear"),
}
display(compare_classifiers(models, X_train_binary, y_train_binary, cv=3))

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
logistic = make_logistic_classifier().fit(X_train_binary, y_train_binary)
positive_label = 1
positive_index = list(logistic.classes_).index(positive_label)
out_of_fold = cross_val_predict(
    make_logistic_classifier(), X_train_binary, y_train_binary,
    cv=cv, method="predict_proba",
)[:, positive_index]
threshold_table = binary_threshold_scores(
    y_train_binary, out_of_fold, thresholds=np.linspace(0.1, 0.9, 9),
    positive_label=positive_label,
)
display(threshold_table)
plot_binary_threshold_scores(threshold_table)

tuned = TunedThresholdClassifierCV(
    estimator=make_logistic_classifier(), scoring="balanced_accuracy", cv=3
).fit(X_train_binary, y_train_binary)
test_probabilities = logistic.predict_proba(X_test_binary)[:, positive_index]
display(binary_probability_metrics(
    y_test_binary, test_probabilities, positive_label=positive_label
))
display(classification_metrics(y_test_binary, tuned.predict(X_test_binary)))
```

`binary_probability_metrics` returns `roc_auc`, `average_precision`, and
`log_loss`; it needs the probability column for the named positive class.
`binary_threshold_scores` returns `threshold`, `precision`, `recall`, `f1`, and
`balanced_accuracy`. This threshold workflow is binary only. Logistic
regression also supports multiclass labels, but selecting one positive-class
threshold is a separate binary decision. State the metric or decision cost used
to choose a threshold. Do not choose it by inspecting held-out test outcomes.
The hard-margin estimator does not return probabilities. Standard soft-margin
SVM returns decision scores; its pipeline does not enable `predict_proba` by
default.

Final diagnostic graphics consume predictions and scores; they do not choose
the model or threshold. Use a held-out set after those choices are complete:

```python
plot_confusion_matrix(
    y_test_binary, tuned.predict(X_test_binary), normalize="true"
)
plot_binary_roc_pr(
    y_test_binary, test_probabilities, positive_label=positive_label
)
plot_binary_calibration(
    y_test_binary, test_probabilities, positive_label=positive_label,
    n_bins=5,
)
```

ROC and precision–recall plots accept positive-class probabilities or decision
scores oriented toward the positive label. Calibration accepts probabilities
only. A normalized confusion matrix divides each row by its true-class count.
On a small test set the calibration bins can be noisy, so report the sample
size alongside the plot.

Use scikit-learn `GridSearchCV` directly for settings such as SVM `C` and
`gamma` or logistic `C`. The pipeline parameter names are `svm__C`,
`svm__gamma`, and `logistic__C`. Search only on training data.

## Hard- and Soft-Margin SVM Pattern

Use `make_hard_margin_svm(kernel="linear")` for linearly separable data and
`kernel="rbf"` for a nonlinear feature space. Its binary estimator solves a
hard-margin problem with no `C`. For more than two classes the pipeline uses
one-versus-one binary models. Every class pair must be separable in its chosen
kernel feature space. The optimizer uses numerical tolerance, and a failed
feasibility or margin check raises `ValueError`.

```python
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

X_separable, y_separable = make_blobs(
    n_samples=36, centers=[(-3, -3), (3, 3)], cluster_std=0.35, random_state=42
)
X_hard_train, X_hard_test, y_hard_train, y_hard_test = train_test_split(
    X_separable, y_separable, test_size=0.25, stratify=y_separable, random_state=42
)
hard = make_hard_margin_svm(kernel="linear").fit(X_hard_train, y_hard_train)
soft = make_svm_classifier(C=1.0, kernel="linear").fit(X_hard_train, y_hard_train)

hard_metrics = classification_metrics(y_hard_test, hard.predict(X_hard_test))
soft_metrics = classification_metrics(y_hard_test, soft.predict(X_hard_test))
display(hard_metrics, soft_metrics)
```

Use small, deliberately separable training data for a hard-margin teaching
example. For an infeasible example, catch `ValueError` and explain why the
constraints cannot hold. Identical feature rows with different labels remain
infeasible even with an RBF kernel. Do not claim that a large soft-margin `C`
is an exact hard margin. The hard-margin solver allocates a dense kernel matrix
and is intended for small educational datasets.

## Clustering Notebook Pattern

K-means has no target labels. Compare multiple cluster counts using the score
table, then show the inertia elbow and silhouette scores. Neither function
chooses a cluster count automatically.

```python
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=60, centers=3, cluster_std=0.5, random_state=42)
cluster_scores = kmeans_cluster_scores(X, cluster_counts=range(1, 7))
display(cluster_scores)
plot_kmeans_cluster_scores(cluster_scores)

model = make_kmeans(n_clusters=3, random_state=42).fit(X)
labels = model.predict(X)
profile = kmeans_cluster_summary(model, X)
display(labels, profile)
plot_cluster_sizes(profile)
plot_cluster_silhouette(model, X, max_samples=40, random_state=42)
centers = profile[["center_feature_0", "center_feature_1"]].to_numpy()
plot_cluster_scatter(X, labels, centers=centers)
```

The table has `n_clusters`, `inertia`, and `silhouette` columns. Silhouette is
`NaN` when there is only one fitted cluster or one cluster per observation.
Both selection metrics use standardized units. K-means centers inside the
pipeline are also standardized unless `scale=False` was requested.
`kmeans_cluster_summary` reports sizes, proportions, and centers after
conversion back to original feature units.
Silhouette values use standardized features; `max_samples` explicitly limits
its quadratic pairwise-distance work. The scatter plot needs exactly two
selected features in original units and applies no projection. For more than
two features, choose two to display and pass matching center columns.

## Notebook Delivery Checks

1. Use only package imports for reusable helpers; keep cells small and ordered.
2. Explain the split, model parameters, score meanings, and hard-margin
   separability assumption near the relevant cells.
3. Use generated datasets or documented small samples; do not add large data.
4. Run `uv run python -m unittest discover -s tests` if package code changes.
5. Execute the notebook with `uv run jupyter nbconvert --to notebook --execute`
   and write the executed copy to a temporary path. Resolve errors before
   handing it off; do not commit stale tracebacks or large incidental outputs.
