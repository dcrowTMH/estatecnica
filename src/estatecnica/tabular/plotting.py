"""Optional plots for model selection summaries."""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    silhouette_samples,
)
from statsmodels.graphics.gofplots import qqplot
from scipy import stats

from .outliers import _series
from estatecnica.core import BootstrapResult
from .stats_tests import ecdf_with_bands, lowess_smooth
from .transforms import PCASummaryResult, make_power_transformer
from .regression import OlsSummaryResult
from .feature_selection import RegularizationPathResult
from .glm import GlmSummaryResult, NegativeBinomialSummaryResult
from .multiple_imputation import (OlsSensitivityResult, PooledMixedOlsResult,
                                  PooledOlsResult)
from .multicategorical_imputation import PooledMultiCategoricalOlsResult
from .missing_outcome import OutcomeSensitivityResult


def plot_outcome_sensitivity(result: OutcomeSensitivityResult, term: str,
                             ax=None, show=True) -> Axes:
    """Plot pooled coefficient intervals across shifts to imputed outcomes."""
    if not isinstance(result, OutcomeSensitivityResult):
        raise ValueError("result must be an OutcomeSensitivityResult")
    if not isinstance(term, str) or term not in result.coefficients["term"].values:
        raise ValueError("term must name a coefficient in the sensitivity result")
    selected = result.coefficients.loc[result.coefficients["term"] == term]
    delta = selected["delta"].to_numpy(dtype=float)
    estimate = selected["estimate"].to_numpy(dtype=float)
    lower = selected["ci_lower"].to_numpy(dtype=float)
    upper = selected["ci_upper"].to_numpy(dtype=float)
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(delta, estimate, marker="o", label="Pooled estimate")
    ax.fill_between(delta, lower, upper, alpha=0.2, label="Confidence interval")
    ax.axhline(0, color="black", linestyle="--")
    ax.axvline(0, color="gray", linestyle=":")
    ax.set(xlabel="Shift to imputed outcome (outcome units)",
           ylabel=f"OLS coefficient: {term}")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_mixed_imputation_trace(result, variable: str,
                                statistic="mean", ax=None, show=True) -> Axes:
    """Plot a per-cycle imputed-value summary for each independent chain."""
    if not isinstance(result, (PooledMixedOlsResult, PooledMultiCategoricalOlsResult)):
        raise ValueError("result must be a mixed or multicategorical pooled OLS result")
    trace = result.chain_trace
    selected = trace.loc[(trace["variable"] == variable) &
                         (trace["statistic"] == statistic)]
    if selected.empty:
        raise ValueError("variable and statistic must identify a trace in result")
    if ax is None:
        _, ax = plt.subplots()
    for number, group in selected.groupby("imputation", sort=True):
        ax.plot(group["cycle"], group["value"], marker=".", alpha=0.7,
                label=f"Chain {number}")
    ax.set(xlabel="Imputation cycle", ylabel=f"Imputed {variable}: {statistic}")
    if result.n_cycles <= 15:
        ax.set_xticks(np.arange(result.n_cycles + 1))
    if result.n_imputations <= 10:
        ax.legend()
    if show:
        plt.show()
    return ax


def plot_ols_sensitivity(result: OlsSensitivityResult, term: str,
                         ax=None, show=True) -> Axes:
    """Plot a pooled coefficient and interval across imputation shifts."""
    if not isinstance(result, OlsSensitivityResult):
        raise ValueError("result must be an OlsSensitivityResult")
    if not isinstance(term, str) or term not in result.coefficients["term"].values:
        raise ValueError("term must name a coefficient in the sensitivity result")
    selected = result.coefficients.loc[result.coefficients["term"] == term]
    if ax is None:
        _, ax = plt.subplots()
    delta = selected["delta"].to_numpy(dtype=float)
    estimate = selected["estimate"].to_numpy(dtype=float)
    lower = selected["ci_lower"].to_numpy(dtype=float)
    upper = selected["ci_upper"].to_numpy(dtype=float)
    ax.plot(delta, estimate, marker="o", label="Pooled estimate")
    ax.fill_between(delta, lower, upper, alpha=0.2, label="Confidence interval")
    ax.axhline(0, color="black", linestyle="--")
    ax.axvline(0, color="gray", linestyle=":")
    ax.set(xlabel=f"Shift in imputed {result.shifted_column} (original units)",
           ylabel=f"OLS coefficient: {term}")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_pooled_ols_intervals(pooled: PooledOlsResult, complete_case=None,
                              exclude_intercept=True, ax=None,
                              show=True) -> Axes:
    """Compare pooled OLS intervals with optional complete-case intervals."""
    if not isinstance(pooled, PooledOlsResult):
        raise ValueError("pooled must be a PooledOlsResult")
    if complete_case is not None and not isinstance(complete_case, OlsSummaryResult):
        raise ValueError("complete_case must be an OlsSummaryResult")
    coefficients = (pooled.coefficients.drop(index="const", errors="ignore")
                    if exclude_intercept else pooled.coefficients)
    if coefficients.empty:
        raise ValueError("no coefficients remain to plot")
    if ax is None:
        _, ax = plt.subplots()
    positions = np.arange(len(coefficients))

    def draw(frame, where, label):
        estimates = frame["estimate"].to_numpy(dtype=float)
        errors = np.vstack((estimates - frame["ci_lower"].to_numpy(dtype=float),
                            frame["ci_upper"].to_numpy(dtype=float) - estimates))
        ax.errorbar(estimates, where, xerr=errors, fmt="o", capsize=3, label=label)

    draw(coefficients, positions + (0.12 if complete_case is not None else 0),
         "Multiple imputation")
    if complete_case is not None:
        if not coefficients.index.isin(complete_case.coefficients.index).all():
            raise ValueError("complete-case result must contain the pooled terms")
        draw(complete_case.coefficients.loc[coefficients.index],
             positions - 0.12, "Complete case")
    ax.axvline(0, color="black", linestyle="--")
    ax.set(yticks=positions, yticklabels=coefficients.index.tolist(),
           xlabel="OLS coefficient")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_glm_coefficient_intervals(summary: GlmSummaryResult,
                                   exponentiate=True, exclude_intercept=True,
                                   ax=None, show=True) -> Axes:
    """Plot odds ratios or mean ratios with confidence intervals."""
    if not isinstance(summary, (GlmSummaryResult, NegativeBinomialSummaryResult)):
        raise ValueError("summary must be a GLM or negative binomial summary")
    coefficients = (summary.coefficients.drop(index="const", errors="ignore")
                    if exclude_intercept else summary.coefficients)
    if coefficients.empty:
        raise ValueError("no coefficients remain to plot")
    prefix = "exp_" if exponentiate else ""
    estimates = coefficients[f"{prefix}estimate"].to_numpy()
    lower = coefficients[f"{prefix}ci_lower"].to_numpy()
    upper = coefficients[f"{prefix}ci_upper"].to_numpy()
    if ax is None:
        _, ax = plt.subplots()
    positions = np.arange(len(coefficients))
    ax.errorbar(estimates, positions,
                xerr=np.vstack((estimates - lower, upper - estimates)),
                fmt="o", capsize=3)
    ax.axvline(1 if exponentiate else 0, color="black", linestyle="--")
    if exponentiate:
        ax.set_xscale("log")
    ax.set(yticks=positions, yticklabels=coefficients.index.tolist(),
           xlabel="Odds or mean ratio" if exponentiate else "Coefficient")
    if show:
        plt.show()
    return ax


def plot_tree_depth_scores(scores: pd.DataFrame, ax: Optional[Axes] = None,
                           show=True) -> Axes:
    """Plot training and CV scores against a decision tree's maximum depth."""
    required = {"max_depth", "score_name", "train_mean", "validation_mean", "validation_std"}
    if not isinstance(scores, pd.DataFrame) or not required.issubset(scores.columns) or scores.empty:
        raise ValueError("scores must come from tree_depth_scores")
    if scores.score_name.nunique() != 1:
        raise ValueError("scores must use one metric")
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(scores.max_depth, scores.train_mean, marker="o", label="Training")
    ax.errorbar(scores.max_depth, scores.validation_mean,
                yerr=scores.validation_std, marker="o", capsize=3,
                label="Cross-validation")
    ax.set(xlabel="Maximum tree depth", ylabel=scores.score_name.iloc[0])
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_regularization_path(result: RegularizationPathResult, axes=None,
                             show=True):
    """Plot cross-validated RMSE and coefficients against penalty strength."""
    if not isinstance(result, RegularizationPathResult):
        raise ValueError("result must be a RegularizationPathResult")
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes = np.asarray(axes)
    if axes.shape != (2,):
        raise ValueError("axes must contain two axes")
    scores = result.scores
    axes[0].errorbar(scores.alpha, scores.validation_mean,
                     yerr=scores.validation_se, marker="o", capsize=3,
                     label="Validation RMSE ± SE")
    axes[0].plot(scores.alpha, scores.train_mean, linestyle="--", label="Training RMSE")
    axes[0].axvline(result.best_alpha, color="tab:green", linestyle=":", label="Minimum RMSE")
    axes[0].axvline(result.alpha_1se, color="tab:red", linestyle=":", label="1 SE choice")
    axes[0].set(xscale="log", xlabel="Penalty (alpha)", ylabel="RMSE")
    axes[0].legend()
    for feature in result.coefficients.columns.drop("alpha"):
        axes[1].plot(result.coefficients.alpha, result.coefficients[feature], label=feature)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axvline(result.alpha_1se, color="tab:red", linestyle=":")
    axes[1].set(xscale="log", xlabel="Penalty (alpha)", ylabel="Model-input coefficient")
    axes[1].legend()
    if show:
        plt.show()
    return axes


def _finite_pair(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or len(a) < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("inputs must be matching finite vectors with at least two rows")
    return a, b


def plot_predicted_vs_actual(y_true, y_pred, ax=None, show=True) -> Axes:
    """Show prediction agreement against the identity line."""
    actual, predicted = _finite_pair(y_true, y_pred)
    if ax is None:
        _, ax = plt.subplots()
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.scatter(actual, predicted, alpha=0.7)
    ax.plot([low, high], [low, high], color="black", linestyle="--")
    ax.set(xlabel="Actual", ylabel="Predicted")
    if show:
        plt.show()
    return ax


def plot_coefficient_intervals(summary: OlsSummaryResult, exclude_intercept=True,
                               ax=None, show=True) -> Axes:
    """Plot OLS coefficient estimates and confidence intervals."""
    if not isinstance(summary, OlsSummaryResult):
        raise ValueError("summary must be an OlsSummaryResult")
    coefficients = summary.coefficients.drop(index="const", errors="ignore") if exclude_intercept else summary.coefficients
    if coefficients.empty:
        raise ValueError("no coefficients remain to plot")
    if ax is None:
        _, ax = plt.subplots()
    positions = np.arange(len(coefficients))
    estimates = coefficients["estimate"].to_numpy()
    errors = np.vstack((estimates - coefficients["ci_lower"].to_numpy(),
                        coefficients["ci_upper"].to_numpy() - estimates))
    ax.errorbar(estimates, positions, xerr=errors, fmt="o", capsize=3)
    ax.axvline(0, color="black", linestyle="--")
    ax.set(yticks=positions, yticklabels=coefficients.index.tolist(), xlabel="Coefficient")
    if show:
        plt.show()
    return ax


def plot_regression_diagnostics(fitted, residuals, leverage=None,
                                cooks_distance=None, axes=None, show=True):
    """Plot residual, Q-Q, scale-location, and influence diagnostics."""
    fit, resid = _finite_pair(fitted, residuals)
    if axes is None:
        _, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = np.asarray(axes)
    if axes.shape != (2, 2):
        raise ValueError("axes must have shape (2, 2)")
    scale = resid.std(ddof=1)
    standardized = resid / scale if scale > 0 else np.zeros_like(resid)
    axes[0, 0].scatter(fit, resid)
    axes[0, 0].axhline(0, color="black", linestyle="--")
    axes[0, 0].set(xlabel="Fitted", ylabel="Residual", title="Residuals vs fitted")
    stats.probplot(resid, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Normal Q-Q")
    axes[1, 0].scatter(fit, np.sqrt(np.abs(standardized)))
    axes[1, 0].set(xlabel="Fitted", ylabel="√|standardized residual|", title="Scale-location")
    if leverage is not None:
        lev, cook = _finite_pair(leverage, cooks_distance if cooks_distance is not None else np.zeros(len(fit)))
        if len(lev) != len(fit):
            raise ValueError("leverage and fitted lengths must match")
        axes[1, 1].scatter(lev, standardized, c=cook, cmap="viridis")
        axes[1, 1].set(xlabel="Leverage", ylabel="Standardized residual", title="Influence (color: Cook's D)")
    else:
        axes[1, 1].scatter(np.arange(len(fit)), standardized)
        axes[1, 1].set(xlabel="Observation", ylabel="Standardized residual", title="Residual order")
    if show:
        plt.show()
    return axes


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


def _binary_plot_inputs(y_true, scores, positive_label, probabilities=False):
    labels = np.asarray(y_true)
    values = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or values.ndim != 1 or len(labels) != len(values):
        raise ValueError("labels and scores must be matching one-dimensional arrays")
    classes = np.unique(labels)
    if len(classes) != 2 or positive_label not in classes:
        raise ValueError("y_true needs two classes including positive_label")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    if probabilities and ((values < 0) | (values > 1)).any():
        raise ValueError("probabilities must be between 0 and 1")
    return labels, values


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels=None,
    normalize: Optional[str] = None,
    ax: Optional[Axes] = None,
    show: bool = True,
) -> Axes:
    """Plot classification errors as counts or row-normalized rates.

    ``normalize='true'`` divides each row by its true-class count.
    This function uses supplied predictions and does not fit a model.
    """
    if normalize not in (None, "true"):
        raise ValueError("normalize must be None or 'true'")
    truth, predicted = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or predicted.ndim != 1 or len(truth) != len(predicted):
        raise ValueError("y_true and y_pred must be matching one-dimensional arrays")
    if len(truth) == 0:
        raise ValueError("at least one observation is required")
    display_labels = np.asarray(labels) if labels is not None else np.unique(
        np.concatenate((truth, predicted))
    )
    matrix = confusion_matrix(truth, predicted, labels=display_labels, normalize=normalize)
    if ax is None:
        _, ax = plt.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=display_labels).plot(
        ax=ax, colorbar=False, values_format=".2f" if normalize else "d"
    )
    if show:
        plt.show()
    return ax


def plot_binary_roc_pr(
    y_true,
    positive_scores,
    positive_label,
    axes: Optional[Tuple[Axes, Axes]] = None,
    show: bool = True,
) -> Tuple[Axes, Axes]:
    """Plot ROC and precision-recall curves from binary prediction scores.

    Scores may be positive-class probabilities or decision scores. Supply
    scores whose larger values mean more evidence for ``positive_label``.
    """
    labels, scores = _binary_plot_inputs(y_true, positive_scores, positive_label)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(
        labels, scores, pos_label=positive_label, ax=axes[0]
    )
    PrecisionRecallDisplay.from_predictions(
        labels, scores, pos_label=positive_label, ax=axes[1]
    )
    if show:
        plt.show()
    return axes


def plot_binary_calibration(
    y_true,
    positive_probabilities,
    positive_label,
    n_bins: int = 10,
    axes: Optional[Tuple[Axes, Axes]] = None,
    show: bool = True,
) -> Tuple[Axes, Axes]:
    """Plot binary probability calibration and the score distribution."""
    labels, probabilities = _binary_plot_inputs(
        y_true, positive_probabilities, positive_label, probabilities=True
    )
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2")
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(10, 4))
    CalibrationDisplay.from_predictions(
        labels == positive_label,
        probabilities,
        n_bins=n_bins,
        ax=axes[0],
    )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].hist(probabilities, bins=n_bins, range=(0, 1), edgecolor="black")
    axes[1].set(xlabel="Predicted positive-class probability", ylabel="Observations")
    if show:
        plt.show()
    return axes


def plot_cluster_sizes(
    summary: pd.DataFrame, ax: Optional[Axes] = None, show: bool = True
) -> Axes:
    """Plot cluster counts from ``kmeans_cluster_summary`` output."""
    if not {"cluster", "size"}.issubset(summary.columns):
        raise ValueError("summary must contain cluster and size columns")
    if ax is None:
        _, ax = plt.subplots()
    ax.bar(summary["cluster"].astype(str), summary["size"])
    ax.set(xlabel="Cluster", ylabel="Observations")
    if show:
        plt.show()
    return ax


def plot_cluster_silhouette(
    model,
    X,
    max_samples: Optional[int] = None,
    random_state: int = 42,
    ax: Optional[Axes] = None,
    show: bool = True,
) -> Axes:
    """Plot per-observation silhouette values for a fitted K-means pipeline.

    Values use the pipeline's scaled feature space. ``max_samples`` explicitly
    limits the O(n²) pairwise-distance computation and retains each cluster.
    """
    if not hasattr(model, "named_steps") or "kmeans" not in model.named_steps:
        raise TypeError("model must be a fitted make_kmeans pipeline")
    labels = np.asarray(model.predict(X))
    n_samples = len(labels)
    if max_samples is not None:
        if not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples < 3:
            raise ValueError("max_samples must be an integer of at least 3")
    unique_labels = np.unique(labels)
    if not 2 <= len(unique_labels) < n_samples:
        raise ValueError("silhouette requires between 2 and n_samples - 1 clusters")
    indices = np.arange(n_samples)
    if max_samples is not None and max_samples < n_samples:
        if max_samples <= len(unique_labels):
            raise ValueError("max_samples must exceed the number of clusters")
        rng = np.random.default_rng(random_state)
        required = np.array([rng.choice(indices[labels == label]) for label in unique_labels])
        remaining = np.setdiff1d(indices, required)
        extra = rng.choice(remaining, size=max_samples - len(required), replace=False)
        indices = np.sort(np.concatenate((required, extra)))
    if isinstance(X, pd.DataFrame):
        sampled = X.iloc[indices]
    else:
        sampled = np.asarray(X)[indices]
    scaler = model.named_steps["scaler"]
    transformed = sampled if scaler == "passthrough" else scaler.transform(sampled)
    selected_labels = labels[indices]
    if len(unique_labels) >= len(indices):
        raise ValueError("silhouette needs more observations than clusters")
    values = silhouette_samples(transformed, selected_labels)
    if ax is None:
        _, ax = plt.subplots()
    y_position = 0
    for label in unique_labels:
        cluster_values = np.sort(values[selected_labels == label])
        positions = np.arange(y_position, y_position + len(cluster_values))
        ax.fill_betweenx(positions, 0, cluster_values, alpha=0.7, label=f"Cluster {label}")
        y_position += len(cluster_values) + 2
    ax.axvline(float(np.mean(values)), color="black", linestyle="--", label="Mean")
    ax.set(
        xlabel="Silhouette value",
        ylabel="Observations grouped by cluster",
        title=f"Silhouette ({len(indices)} of {n_samples} observations)",
    )
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_cluster_scatter(
    X,
    labels,
    centers=None,
    ax: Optional[Axes] = None,
    show: bool = True,
) -> Axes:
    """Plot two selected original-unit features and their cluster labels.

    Pass exactly two feature columns. Optional centers must use the same two
    columns and be ordered by ascending cluster label.
    """
    features = np.asarray(X, dtype=float)
    assignments = np.asarray(labels)
    if features.ndim != 2 or features.shape[1] != 2:
        raise ValueError("X must contain exactly two selected feature columns")
    if assignments.ndim != 1 or len(assignments) != len(features):
        raise ValueError("labels must contain one cluster per row of X")
    if not np.isfinite(features).all():
        raise ValueError("X must contain finite values")
    unique_labels = np.unique(assignments)
    if ax is None:
        _, ax = plt.subplots()
    for label in unique_labels:
        rows = features[assignments == label]
        ax.scatter(rows[:, 0], rows[:, 1], s=25, label=f"Cluster {label}")
    if centers is not None:
        points = np.asarray(centers, dtype=float)
        if points.shape != (len(unique_labels), 2) or not np.isfinite(points).all():
            raise ValueError("centers must have one finite two-feature row per cluster")
        ax.scatter(points[:, 0], points[:, 1], marker="X", s=120, c="black", label="Centers")
    names = list(X.columns) if isinstance(X, pd.DataFrame) else ["Feature 0", "Feature 1"]
    ax.set(xlabel=names[0], ylabel=names[1])
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_outlier_boxplot(values, ax: Optional[Axes] = None, show: bool = True) -> Axes:
    """Show the distribution and potential univariate outliers."""
    series, numeric = _series(values)
    if ax is None:
        _, ax = plt.subplots()
    ax.boxplot(numeric, vert=True)
    ax.set(ylabel=series.name or "Value", xticks=[])
    if show:
        plt.show()
    return ax


def plot_outlier_qq(values, ax: Optional[Axes] = None, show: bool = True) -> Axes:
    """Compare observed quantiles with a normal reference distribution."""
    series, numeric = _series(values)
    if ax is None:
        _, ax = plt.subplots()
    qqplot(numeric, line="q", ax=ax)
    ax.set(title=f"Normal Q–Q: {series.name or 'Value'}")
    if show:
        plt.show()
    return ax


def plot_group_comparison(groups, labels=None, ax: Optional[Axes] = None,
                          show: bool = True) -> Axes:
    """Show group distributions with boxplots and individual observations."""
    from estatecnica.core import validate_groups
    samples = validate_groups(*groups)
    if labels is None:
        labels = [f"Group {i + 1}" for i in range(len(samples))]
    if len(labels) != len(samples):
        raise ValueError("labels must match the number of groups")
    if ax is None:
        _, ax = plt.subplots()
    ax.boxplot(samples, tick_labels=labels)
    for position, sample in enumerate(samples, 1):
        ax.scatter(np.full(len(sample), position), sample, alpha=0.55, s=18)
    ax.set(ylabel="Value")
    if show:
        plt.show()
    return ax


def plot_ecdf_bands(values, alpha=0.05, ax: Optional[Axes] = None,
                    show: bool = True) -> Axes:
    """Plot an empirical CDF with DKW confidence bands."""
    frame = ecdf_with_bands(values, alpha=alpha)
    if ax is None:
        _, ax = plt.subplots()
    ax.step(frame.value, frame.ecdf, where="post", label="ECDF")
    ax.fill_between(frame.value, frame.dkw_lower, frame.dkw_upper,
                    step="post", alpha=0.2, label="DKW band")
    ax.set(xlabel="Value", ylabel="Cumulative probability", ylim=(0, 1))
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_lowess_fit(x, y, frac=0.3, ax: Optional[Axes] = None,
                    show: bool = True) -> Axes:
    """Plot observations and their exploratory LOWESS fit."""
    from estatecnica.core import validate_paired_1d
    first, second = validate_paired_1d(x, y)
    curve = lowess_smooth(first, second, frac=frac)
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(first, second, s=20, alpha=0.5, label="Observed")
    ax.plot(curve.x, curve.fitted, label="LOWESS")
    ax.set(xlabel="x", ylabel="y")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_bootstrap_distribution(result: BootstrapResult,
                                ax: Optional[Axes] = None, show: bool = True) -> Axes:
    """Plot bootstrap estimates and the interval returned by ``bootstrap_ci``."""
    if not isinstance(result, BootstrapResult) or not result.distribution:
        raise ValueError("result must come from bootstrap_ci")
    if ax is None:
        _, ax = plt.subplots()
    ax.hist(result.distribution, bins="auto", alpha=0.7)
    ax.axvline(result.ci_lower, color="black", linestyle="--")
    ax.axvline(result.ci_upper, color="black", linestyle="--")
    ax.axvline(result.estimate, color="tab:red")
    ax.set(xlabel="Bootstrap statistic", ylabel="Frequency")
    if show:
        plt.show()
    return ax


def plot_missing_summary(summary: pd.DataFrame, ax: Optional[Axes] = None,
                         show: bool = True) -> Axes:
    """Plot the missing fraction returned by ``missing_summary``."""
    if not isinstance(summary, pd.DataFrame) or "missing_fraction" not in summary:
        raise ValueError("summary must come from missing_summary")
    if ax is None:
        _, ax = plt.subplots()
    ax.bar(summary.index.astype(str), summary["missing_fraction"])
    ax.set(ylabel="Missing fraction", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=45)
    if show:
        plt.show()
    return ax


def plot_missing_matrix(X: pd.DataFrame, max_rows=200,
                        ax: Optional[Axes] = None, show: bool = True) -> Axes:
    """Show a bounded sample of row-by-column missingness flags."""
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    flags = X.iloc[:max_rows].isna().to_numpy(dtype=int)
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(flags, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set(xticks=np.arange(X.shape[1]), xticklabels=X.columns,
           xlabel="Feature", ylabel="Row", title=f"Missingness: first {len(flags)} rows")
    ax.tick_params(axis="x", rotation=45)
    if show:
        plt.show()
    return ax


def plot_missing_correlation(corr: pd.DataFrame, ax: Optional[Axes] = None,
                             show: bool = True) -> Axes:
    """Heatmap of pairwise missingness-indicator correlations."""
    if (not isinstance(corr, pd.DataFrame) or corr.empty or
            not corr.index.equals(corr.columns)):
        raise ValueError("corr must be a square named correlation DataFrame")
    if ax is None:
        _, ax = plt.subplots()
    image = ax.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set(xticks=np.arange(len(corr)), yticks=np.arange(len(corr)),
           xticklabels=corr.columns, yticklabels=corr.index)
    ax.figure.colorbar(image, ax=ax, label="Missingness correlation")
    ax.tick_params(axis="x", rotation=45)
    if show:
        plt.show()
    return ax


def plot_pca_variance(summary: PCASummaryResult, ax: Optional[Axes] = None,
                      show: bool = True) -> Axes:
    """Plot per-component and cumulative explained variance."""
    if not isinstance(summary, PCASummaryResult):
        raise ValueError("summary must come from pca_summary")
    if ax is None:
        _, ax = plt.subplots()
    positions = np.arange(1, len(summary.explained_variance_ratio) + 1)
    ax.bar(positions, summary.explained_variance_ratio, alpha=0.65,
           label="Individual")
    ax.plot(positions, summary.cumulative_variance, marker="o", label="Cumulative")
    for reference in (0.8, 0.9, 0.95):
        ax.axhline(reference, color="grey", linestyle=":", linewidth=0.8)
    ax.set(xlabel="Principal component", ylabel="Explained variance fraction",
           ylim=(0, 1.05), xticks=positions)
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_pca_biplot(summary: PCASummaryResult, pc_x=1, pc_y=2,
                    top_loadings=5, ax: Optional[Axes] = None,
                    show: bool = True) -> Axes:
    """Scatter two component scores with the strongest loading directions."""
    if not isinstance(summary, PCASummaryResult):
        raise ValueError("summary must come from pca_summary")
    columns = list(summary.scores.columns)
    if (not isinstance(pc_x, int) or not isinstance(pc_y, int) or pc_x == pc_y or
            min(pc_x, pc_y) < 1 or max(pc_x, pc_y) > len(columns)):
        raise ValueError("pc_x and pc_y must name distinct available components")
    if not isinstance(top_loadings, int) or top_loadings < 1:
        raise ValueError("top_loadings must be positive")
    x_name, y_name = columns[pc_x - 1], columns[pc_y - 1]
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(summary.scores[x_name], summary.scores[y_name], alpha=0.55)
    loading = summary.loadings[[x_name, y_name]]
    strength = np.linalg.norm(loading.to_numpy(), axis=1)
    selected = loading.iloc[np.argsort(strength)[-top_loadings:]]
    score_scale = max(1, float(np.abs(summary.scores[[x_name, y_name]]).to_numpy().max()))
    loading_scale = max(1e-12, float(np.abs(loading.to_numpy()).max()))
    factor = 0.75 * score_scale / loading_scale
    for feature, row in selected.iterrows():
        dx, dy = float(row[x_name] * factor), float(row[y_name] * factor)
        ax.arrow(0, 0, dx, dy, color="tab:red", head_width=0.04 * score_scale,
                 length_includes_head=True)
        ax.text(dx, dy, str(feature), color="tab:red")
    ax.set(xlabel=x_name, ylabel=y_name)
    if show:
        plt.show()
    return ax


def plot_transform_comparison(values, method="yeo-johnson", axes=None,
                              show: bool = True):
    """Compare a fitted exploratory power transform with the original values."""
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or len(sample) < 3 or not np.isfinite(sample).all():
        raise ValueError("values need at least three finite numbers")
    transformed = make_power_transformer(method=method).fit_transform(
        pd.DataFrame({"value": sample}))["value"].to_numpy()
    if axes is None:
        _, axes = plt.subplots(2, 2, figsize=(9, 7))
    axes = np.asarray(axes)
    if axes.shape != (2, 2):
        raise ValueError("axes must have shape (2, 2)")
    for row, data, title in ((0, sample, "Original"),
                             (1, transformed, "Transformed")):
        axes[row, 0].hist(data, bins="auto")
        axes[row, 0].set(title=f"{title} distribution")
        qqplot(data, line="q", ax=axes[row, 1])
        axes[row, 1].set(title=f"{title} Q–Q")
    if show:
        plt.show()
    return axes
