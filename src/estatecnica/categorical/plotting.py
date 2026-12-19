"""Reusable plotting helpers for categorical workflows."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from estatecnica.core import CategoricalTestResult, StatTestResult


def plot_contingency_residuals(result: CategoricalTestResult,
                               ax: Optional[Axes] = None, show: bool = True) -> Axes:
    """Heatmap of adjusted Pearson residuals from a chi-square test."""
    if not isinstance(result, CategoricalTestResult):
        raise ValueError("result must come from chi_square_independence_test")
    frame = result.standardized_residuals
    if ax is None:
        _, ax = plt.subplots()
    magnitude = max(1, float(np.abs(frame.to_numpy()).max()))
    image = ax.imshow(frame, cmap="coolwarm", vmin=-magnitude, vmax=magnitude)
    ax.set(xticks=np.arange(frame.shape[1]), yticks=np.arange(frame.shape[0]),
           xticklabels=frame.columns, yticklabels=frame.index,
           xlabel="Column category", ylabel="Row category")
    ax.figure.colorbar(image, ax=ax, label="Adjusted Pearson residual")
    if show:
        plt.show()
    return ax


def plot_proportion_intervals(results, labels=None, ax: Optional[Axes] = None,
                              show: bool = True) -> Axes:
    """Plot estimated proportions and their confidence intervals."""
    results = list(results)
    if not results or any(not isinstance(item, StatTestResult) or
                          item.effect_size_name != "proportion" or
                          item.ci_lower is None for item in results):
        raise ValueError("results must be proportion test results with intervals")
    if labels is None:
        labels = [f"Group {i + 1}" for i in range(len(results))]
    if len(labels) != len(results):
        raise ValueError("labels must match results")
    if ax is None:
        _, ax = plt.subplots()
    values = np.array([item.effect_size for item in results])
    errors = np.array([[item.effect_size - item.ci_lower for item in results],
                       [item.ci_upper - item.effect_size for item in results]])
    ax.errorbar(np.arange(len(results)), values, yerr=errors, fmt="o", capsize=3)
    ax.set(xticks=np.arange(len(results)), xticklabels=labels,
           ylabel="Proportion", ylim=(0, 1))
    if show:
        plt.show()
    return ax
