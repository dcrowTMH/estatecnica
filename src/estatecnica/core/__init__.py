"""Core shared results and validation for estatecnica."""

from .types import BootstrapResult, CategoricalTestResult, PostHocResult, StatTestResult
from .validation import (validate_alpha, validate_alternative, validate_groups,
                         validate_numeric_1d, validate_paired_1d)

__all__ = ["BootstrapResult", "CategoricalTestResult", "PostHocResult", "StatTestResult",
           "validate_alpha", "validate_alternative", "validate_groups",
           "validate_numeric_1d", "validate_paired_1d"]
