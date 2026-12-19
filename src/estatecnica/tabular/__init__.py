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
from .feature_selection import grouped_permutation_importance, nested_selection_scores
from .missing import missingness_associations
from .outliers import (
    ESDResult,
    GrubbsResult,
    OutlierClipper,
    add_outlier_flags,
    generalized_esd_test,
    grubbs_test,
    outlier_flags,
    outlier_report,
)
from .regression import OlsSummaryResult, fit_ols_summary, regression_metrics
from .stats_tests import simulate_one_sample_ttest
from .transforms import TrendDetrender
from .uncertainty import conformal_regression_intervals
from .validation import (
    ClassificationSplit,
    compare_classifiers_on_validation,
    cross_validate_classifier,
    split_classification_data,
    stratified_folds,
)

__all__ = [
    "HardMarginSVM",
    "ClassificationSplit",
    "ESDResult",
    "GrubbsResult",
    "OutlierClipper",
    "OlsSummaryResult",
    "TrendDetrender",
    "add_outlier_flags",
    "binary_probability_metrics",
    "binary_threshold_scores",
    "classification_metrics",
    "compare_classifiers",
    "compare_classifiers_on_validation",
    "conformal_regression_intervals",
    "cross_validate_classifier",
    "fit_ols_summary",
    "generalized_esd_test",
    "grouped_permutation_importance",
    "grubbs_test",
    "kmeans_cluster_scores",
    "kmeans_cluster_summary",
    "knn_neighbor_scores",
    "make_hard_margin_svm",
    "make_kmeans",
    "make_knn_classifier",
    "make_logistic_classifier",
    "make_svm_classifier",
    "missingness_associations",
    "nested_selection_scores",
    "outlier_flags",
    "outlier_report",
    "regression_metrics",
    "simulate_one_sample_ttest",
    "split_classification_data",
    "stratified_folds",
]
