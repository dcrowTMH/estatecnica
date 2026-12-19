"""Input checks shared by numerical and categorical tests."""

import numpy as np
import pandas as pd


def validate_alpha(alpha):
    if isinstance(alpha, (bool, str, bytes)) or not np.isscalar(alpha):
        raise ValueError("alpha must be finite and between 0 and 1")
    try:
        valid = np.isfinite(alpha) and 0 < alpha < 1
    except TypeError:
        valid = False
    if not valid:
        raise ValueError("alpha must be finite and between 0 and 1")
    return float(alpha)


def validate_alternative(alternative):
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
    return alternative


def validate_numeric_1d(values, name="values", min_size=2):
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if result.ndim != 1 or len(result) < min_size or not np.isfinite(result).all():
        raise ValueError(f"{name} needs at least {min_size} finite numeric values")
    return result


def validate_paired_1d(x, y):
    first = validate_numeric_1d(x, "x")
    second = validate_numeric_1d(y, "y")
    if len(first) != len(second):
        raise ValueError("paired samples must have equal lengths")
    if isinstance(x, pd.Series) and isinstance(y, pd.Series) and not x.index.equals(y.index):
        raise ValueError("paired pandas samples must have matching indices")
    return first, second


def validate_groups(*groups, min_groups=2, min_size=2):
    if len(groups) < min_groups:
        raise ValueError(f"at least {min_groups} groups are required")
    return tuple(validate_numeric_1d(group, f"group {i}", min_size)
                 for i, group in enumerate(groups))
