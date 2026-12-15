"""Optional plots for model selection summaries."""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes


def plot_knn_neighbor_scores(
    scores: pd.DataFrame, ax: Optional[Axes] = None, show: bool = True
) -> Axes:
    """Plot training and validation scores against KNN neighbor count."""
    required = {"n_neighbors", "train_mean", "validation_mean", "validation_std"}
    if not required.issubset(scores.columns):
        raise ValueError(f"scores must contain {sorted(required)}")
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(scores["n_neighbors"], scores["train_mean"], marker="o", label="Training")
    ax.errorbar(
        scores["n_neighbors"],
        scores["validation_mean"],
        yerr=scores["validation_std"],
        marker="o",
        label="Validation",
    )
    ax.set(xlabel="Neighbors (k)", ylabel="Cross-validation score")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_kmeans_cluster_scores(
    scores: pd.DataFrame,
    axes: Optional[Tuple[Axes, Axes]] = None,
    show: bool = True,
) -> Tuple[Axes, Axes]:
    """Plot inertia and silhouette against K-means cluster count."""
    required = {"n_clusters", "inertia", "silhouette"}
    if not required.issubset(scores.columns):
        raise ValueError(f"scores must contain {sorted(required)}")
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(scores["n_clusters"], scores["inertia"], marker="o")
    axes[0].set(xlabel="Clusters (k)", ylabel="Inertia")
    axes[1].plot(scores["n_clusters"], scores["silhouette"], marker="o")
    axes[1].set(xlabel="Clusters (k)", ylabel="Silhouette score")
    if show:
        plt.show()
    return axes


def plot_binary_threshold_scores(
    scores: pd.DataFrame, ax: Optional[Axes] = None, show: bool = True
) -> Axes:
    """Plot classification metrics against the probability threshold."""
    required = {"threshold", "precision", "recall", "f1", "balanced_accuracy"}
    if not required.issubset(scores.columns):
        raise ValueError(f"scores must contain {sorted(required)}")
    if ax is None:
        _, ax = plt.subplots()
    for metric in ("precision", "recall", "f1", "balanced_accuracy"):
        ax.plot(scores["threshold"], scores[metric], label=metric)
    ax.set(xlabel="Positive-class probability threshold", ylabel="Score", ylim=(0, 1.05))
    ax.legend()
    if show:
        plt.show()
    return ax
