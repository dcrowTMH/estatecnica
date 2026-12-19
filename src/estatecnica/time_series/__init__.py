"""Time-series utilities for estatecnica."""

from .analysis import TimeSeriesAnalyzer
from .forecast import TimeSeriesForcastor, TimeSeriesForecaster
from .features import future_time_index, make_fourier_features
from .transforms import fill_time_series_gaps
from .validation import rolling_origin_folds
from .change_detection import (
    CusumCalibration, CusumMonitor, CusumResult, EwmaMonitor, EwmaResult,
    baseline_diagnostics, calibrate_cusum_limit,
    cusum_detect, estimate_baseline_stats,
    evaluate_online_alarms, ewma_chart,
)

__all__ = [
    "TimeSeriesAnalyzer", "TimeSeriesForecaster", "TimeSeriesForcastor",
    "CusumCalibration", "CusumMonitor", "CusumResult", "EwmaMonitor", "EwmaResult",
    "baseline_diagnostics", "calibrate_cusum_limit", "cusum_detect", "estimate_baseline_stats",
    "evaluate_online_alarms", "ewma_chart",
    "future_time_index", "make_fourier_features", "rolling_origin_folds",
    "fill_time_series_gaps",
]
