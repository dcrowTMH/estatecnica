"""Model evaluation and selection summaries for numeric tables."""

from typing import Any, Dict, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from .classification import make_knn_classifier
from .clustering import make_kmeans


def classification_metrics(y_true, y_pred) -> Dict[str, Any]:
    """Return common classification metrics and the sorted confusion labels."""
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if truth.ndim != 1 or predicted.ndim != 1 or len(truth) != len(predicted):
        raise ValueError("y_true and y_pred must be matching one-dimensional labels")
    if len(truth) == 0:
        raise ValueError("classification metrics require at least one observation")
    labels = np.unique(np.concatenate((truth, predicted)))
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "labels": labels,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels),
    }


def _binary_inputs(y_true, positive_probabilities, positive_label):
    """Validate binary labels and positive-class probabilities."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(positive_probabilities, dtype=float)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must be matching one-dimensional arrays")
    classes = np.unique(labels)
    if len(classes) != 2 or positive_label not in classes:
        raise ValueError("y_true needs two classes including positive_label")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("probabilities must be finite values between 0 and 1")
    return labels == positive_label, probabilities


def binary_probability_metrics(
    y_true, positive_probabilities, positive_label
) -> Dict[str, float]:
    """Evaluate positive-class probabilities for a binary classifier.

    Select the probability column using the fitted model's ``classes_``.
    These metrics do not require a decision threshold.
    """
    truth, probabilities = _binary_inputs(
        y_true, positive_probabilities, positive_label
    )
    return {
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "log_loss": float(log_loss(truth, probabilities, labels=[False, True])),
    }


def binary_threshold_scores(
    y_true, positive_probabilities, thresholds: Iterable[float], positive_label
) -> pd.DataFrame:
    """Return label metrics for candidate binary probability thresholds.

    Use validation or out-of-fold probabilities, never test probabilities,
    when choosing a threshold.
    """
    truth, probabilities = _binary_inputs(
        y_true, positive_probabilities, positive_label
    )
    candidates = list(thresholds)
    if not candidates:
        raise ValueError("thresholds must contain at least one value")
    rows = []
    for threshold in candidates:
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("thresholds must be finite values between 0 and 1")
        predicted = probabilities >= threshold
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(truth, predicted, zero_division=0)),
                "recall": float(recall_score(truth, predicted, zero_division=0)),
                "f1": float(f1_score(truth, predicted, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            }
        )
    return pd.DataFrame(rows)


def compare_classifiers(
    models: Mapping[str, Any], X, y, cv: int = 5
) -> pd.DataFrame:
    """Compare classifiers with stratified cross-validation on training data.

    A model that cannot fit a fold has a failed row with its error instead of
    an invented score. Keep a separate test set for final evaluation.
    """
    if not models:
        raise ValueError("models must contain at least one named estimator")
    if not isinstance(cv, int) or isinstance(cv, bool) or cv < 2:
        raise ValueError("cv must be an integer of at least 2")
    targets = np.asarray(y)
    if targets.ndim != 1 or len(targets) != len(X):
        raise ValueError("y must contain one label for each row of X")
    _, class_counts = np.unique(targets, return_counts=True)
    if len(class_counts) < 2 or class_counts.min() < cv:
        raise ValueError("each of at least two classes needs at least cv observations")
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    rows = []
    for name, model in models.items():
        row = {"model": name, "status": "ok", "error": None}
        try:
            scores = cross_validate(
                model,
                X,
                y,
                cv=folds,
                scoring={"balanced_accuracy": "balanced_accuracy", "macro_f1": "f1_macro"},
                error_score="raise",
            )
            for metric in ("balanced_accuracy", "macro_f1"):
                values = scores[f"test_{metric}"]
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std())
        except (ValueError, RuntimeError) as exc:
            row.update(status="failed", error=str(exc).splitlines()[0])
            for metric in ("balanced_accuracy", "macro_f1"):
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def knn_neighbor_scores(
    X,
    y,
    neighbors: Iterable[int],
    cv: int = 5,
    scoring: str = "balanced_accuracy",
    weights: str = "uniform",
) -> pd.DataFrame:
    """Score KNN neighbor counts using stratified cross-validation.

    Supply training data only; reserve a separate test set for final evaluation.
    Scaling is fitted independently inside every cross-validation fold.
    """
    counts = list(neighbors)
    if not counts:
        raise ValueError("neighbors must contain at least one candidate")
    if not isinstance(cv, int) or isinstance(cv, bool) or cv < 2:
        raise ValueError("cv must be an integer of at least 2")
    targets = np.asarray(y)
    if targets.ndim != 1 or len(targets) != len(X):
        raise ValueError("y must contain one label for each row of X")
    _, class_counts = np.unique(targets, return_counts=True)
    if len(class_counts) < 2 or class_counts.min() < cv:
        raise ValueError("each of at least two classes needs at least cv observations")
    min_train_size = len(targets) - int(np.ceil(len(targets) / cv))
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    rows = []
    for count in counts:
        model = make_knn_classifier(n_neighbors=count, weights=weights)
        if count > min_train_size:
            raise ValueError("n_neighbors exceeds the smallest cross-validation training fold")
        scores = cross_validate(
            model, X, y, cv=folds, scoring=scoring, return_train_score=True, error_score="raise"
        )
        rows.append(
            {
                "n_neighbors": count,
                "train_mean": float(scores["train_score"].mean()),
                "validation_mean": float(scores["test_score"].mean()),
                "validation_std": float(scores["test_score"].std()),
            }
        )
    return pd.DataFrame(rows)


def kmeans_cluster_scores(
    X,
    cluster_counts: Iterable[int],
    random_state: int = 42,
    n_init: int = 10,
) -> pd.DataFrame:
    """Return K-means inertia and silhouette across candidate cluster counts.

    Inertia and silhouette use standardized feature units. Silhouette is NaN
    when the fitted labels contain fewer than two or one per observation.
    """
    counts = list(cluster_counts)
    if not counts:
        raise ValueError("cluster_counts must contain at least one candidate")
    n_samples = len(X)
    rows = []
    for count in counts:
        model = make_kmeans(count, random_state=random_state, n_init=n_init)
        if count > n_samples:
            raise ValueError("n_clusters cannot exceed the number of observations")
        labels = model.fit_predict(X)
        transformed = model.named_steps["scaler"].transform(X)
        n_labels = len(np.unique(labels))
        score = (
            float(silhouette_score(transformed, labels))
            if 2 <= n_labels < n_samples
            else float("nan")
        )
        rows.append(
            {
                "n_clusters": count,
                "inertia": float(model.named_steps["kmeans"].inertia_),
                "silhouette": score,
            }
        )
    return pd.DataFrame(rows)


def kmeans_cluster_summary(model, X) -> pd.DataFrame:
    """Summarize fitted cluster sizes and centers in original feature units."""
    if not hasattr(model, "named_steps") or "kmeans" not in model.named_steps:
        raise TypeError("model must be a fitted make_kmeans pipeline")
    labels = model.predict(X)
    centers = model.named_steps["kmeans"].cluster_centers_
    scaler = model.named_steps["scaler"]
    if scaler != "passthrough":
        centers = scaler.inverse_transform(centers)
    names = (
        list(X.columns)
        if isinstance(X, pd.DataFrame)
        else [f"feature_{index}" for index in range(centers.shape[1])]
    )
    if len(names) != centers.shape[1]:
        raise ValueError("X has the wrong number of feature columns")
    counts = np.bincount(labels, minlength=len(centers))
    summary = pd.DataFrame(
        {
            "cluster": np.arange(len(centers)),
            "size": counts,
            "proportion": counts / len(labels),
        }
    )
    for index, name in enumerate(names):
        summary[f"center_{name}"] = centers[:, index]
    return summary
