"""Tabular-data utilities for estatecnica."""

from .analysis import (
    binary_probability_metrics,
    binary_threshold_scores,
    classification_metrics,
    compare_classifiers,
    kmeans_cluster_scores,
    kmeans_cluster_summary,
    knn_neighbor_scores,
)
from .classification import (
    HardMarginSVM,
    make_hard_margin_svm,
    make_knn_classifier,
    make_logistic_classifier,
    make_svm_classifier,
)
from .clustering import make_kmeans
from .stats_tests import simulate_one_sample_ttest

__all__ = [
    "HardMarginSVM",
    "binary_probability_metrics",
    "binary_threshold_scores",
    "classification_metrics",
    "compare_classifiers",
    "kmeans_cluster_scores",
    "kmeans_cluster_summary",
    "knn_neighbor_scores",
    "make_hard_margin_svm",
    "make_kmeans",
    "make_knn_classifier",
    "make_logistic_classifier",
    "make_svm_classifier",
    "simulate_one_sample_ttest",
]
