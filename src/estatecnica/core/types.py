"""Shared result types for statistical inference."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class StatTestResult:
    """A named statistical test, effect, and interval where meaningful."""

    test_name: str
    method_family: str
    statistic: float
    pvalue: float
    reject_null: bool
    alpha: float
    alternative: str
    effect_size: Optional[float] = None
    effect_size_name: Optional[str] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    ci_level: Optional[float] = None
    sample_sizes: Tuple[int, ...] = ()
    warnings: Tuple[str, ...] = ()
    details: Dict[str, Any] = field(default_factory=dict)
    ci_estimand: Optional[str] = None
    ci_method: Optional[str] = None


@dataclass(frozen=True)
class PostHocResult:
    """Pairwise group comparisons with adjusted p-values."""

    method: str
    comparisons: pd.DataFrame


@dataclass(frozen=True)
class BootstrapResult:
    """Resampled estimate and confidence interval."""

    estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_resamples: int
    method: str
    distribution: Tuple[float, ...] = ()


@dataclass(frozen=True)
class CategoricalTestResult:
    """Chi-square test with expected counts and cell diagnostics."""

    test: StatTestResult
    expected: pd.DataFrame
    standardized_residuals: pd.DataFrame
    cramers_v: float
    phi: Optional[float]
