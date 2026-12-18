"""Baseline-fitted CUSUM and EWMA monitoring for independent observations."""

import numpy as np
import pandas as pd
from scipy.stats import linregress
from scipy.stats import median_abs_deviation
from statsmodels.stats.diagnostic import acorr_ljungbox

from .results import CusumResult, EwmaResult


def _valid_series(series, name, minimum):
    if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must be a pandas Series with a DatetimeIndex")
    if len(series) < minimum:
        raise ValueError(f"{name} needs at least {minimum} observations")
    if series.index.hasnans or not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must have unique, increasing timestamps")
    try:
        values = series.to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _inputs(baseline, monitoring, target, sigma, scale_method, min_baseline_size):
    _check_baseline_size(min_baseline_size)
    baseline_values = _valid_series(baseline, "baseline", min_baseline_size)
    values = _valid_series(monitoring, "monitoring", 1)
    if baseline.index[-1] >= monitoring.index[0]:
        raise ValueError("monitoring must start after the baseline ends")
    if target is None:
        target = float(baseline_values.mean())
    if sigma is None:
        _, sigma = estimate_baseline_stats(baseline, scale_method=scale_method)
    if not np.isfinite(target):
        raise ValueError("target must be finite")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    return values, float(target), float(sigma)


def _check_baseline_size(size):
    if not isinstance(size, int) or isinstance(size, bool) or size < 2:
        raise ValueError("min_baseline_size must be an integer of at least 2")


def baseline_diagnostics(baseline: pd.Series) -> dict:
    """Return advisory baseline scale, trend, and autocorrelation diagnostics."""
    values = _valid_series(baseline, "baseline", 3)
    lag = min(10, max(1, len(values) // 5))
    return {
        "n_observations": len(values),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "lag1_autocorrelation": float(pd.Series(values).autocorr()),
        "ljung_box_lag": lag,
        "ljung_box_pvalue": float(acorr_ljungbox(values, lags=[lag], return_df=True)["lb_pvalue"].iloc[0]),
        "trend_slope_per_observation": float(linregress(np.arange(len(values)), values).slope),
    }


def estimate_baseline_stats(baseline: pd.Series, scale_method="std"):
    """Estimate baseline mean and scale from independent historical observations."""
    values = _valid_series(baseline, "baseline", 2)
    if scale_method == "std":
        sigma = values.std(ddof=1)
    elif scale_method == "mad":
        sigma = median_abs_deviation(values, scale="normal")
    elif scale_method == "moving_range":
        sigma = np.abs(np.diff(values)).mean() / 1.128
    else:
        raise ValueError("scale_method must be 'std', 'mad', or 'moving_range'")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("baseline scale must be positive and finite")
    return float(values.mean()), float(sigma)


def _timestamp_value(timestamp, value, last_timestamp):
    stamp = pd.Timestamp(timestamp)
    if pd.isna(stamp) or (last_timestamp is not None and stamp <= last_timestamp):
        raise ValueError("update timestamp must be after the previous observation")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("update value must be finite and numeric") from exc
    if not np.isfinite(number):
        raise ValueError("update value must be finite and numeric")
    return stamp, number


class CusumMonitor:
    """Persistent two-sided CUSUM state for one observation at a time."""

    def __init__(self, target, sigma, k=0.5, h=5.0, last_timestamp=None):
        if not np.isfinite(target) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("target must be finite and sigma positive")
        if not np.isfinite(k) or k < 0 or not np.isfinite(h) or h <= 0:
            raise ValueError("k must be nonnegative and h positive")
        self.target, self.sigma, self.k, self.h = map(float, (target, sigma, k, h))
        self.last_timestamp = last_timestamp
        self.cusum_pos = self.cusum_neg = 0.0
        self.alarm_pos = self.alarm_neg = False

    @classmethod
    def from_baseline(cls, baseline, scale_method="std", k=0.5, h=5.0,
                      min_baseline_size=30, target=None, sigma=None):
        _check_baseline_size(min_baseline_size)
        values = _valid_series(baseline, "baseline", min_baseline_size)
        if target is None:
            target = float(values.mean())
        if sigma is None:
            _, sigma = estimate_baseline_stats(baseline, scale_method)
        return cls(target, sigma, k, h, baseline.index[-1])

    def update(self, timestamp, value):
        """Advance state and return this observation's trace and alarm event."""
        stamp, number = _timestamp_value(timestamp, value, self.last_timestamp)
        score = (number - self.target) / self.sigma
        positive = max(0.0, self.cusum_pos + score - self.k)
        negative = max(0.0, self.cusum_neg - score - self.k)
        alarm_pos, alarm_neg = positive > self.h, negative > self.h
        event_pos = alarm_pos and not self.alarm_pos
        event_neg = alarm_neg and not self.alarm_neg
        self.cusum_pos, self.cusum_neg = positive, negative
        self.alarm_pos, self.alarm_neg = alarm_pos, alarm_neg
        self.last_timestamp = stamp
        return {"value": number, "z_score": score, "cusum_pos": positive,
                "cusum_neg": negative, "alarm_pos": alarm_pos,
                "alarm_neg": alarm_neg, "alarm": alarm_pos or alarm_neg,
                "alarm_event_pos": event_pos, "alarm_event_neg": event_neg,
                "alarm_event": event_pos or event_neg}


class EwmaMonitor:
    """Persistent EWMA state with limits based on a fixed baseline."""

    def __init__(self, target, sigma, lam=0.2, width=3.0, exact_limits=True,
                 last_timestamp=None):
        if not np.isfinite(target) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("target must be finite and sigma positive")
        if not np.isfinite(lam) or not 0 < lam <= 1:
            raise ValueError("lam must be between 0 and 1")
        if not np.isfinite(width) or width <= 0:
            raise ValueError("width must be positive")
        if not isinstance(exact_limits, bool):
            raise ValueError("exact_limits must be Boolean")
        self.target, self.sigma = float(target), float(sigma)
        self.lam, self.width = float(lam), float(width)
        self.exact_limits = exact_limits
        self.last_timestamp = last_timestamp
        self.ewma = self.target
        self.n_updates = 0
        self.alarm_upper = self.alarm_lower = False

    @classmethod
    def from_baseline(cls, baseline, scale_method="std", lam=0.2, width=3.0,
                      exact_limits=True, min_baseline_size=30, target=None, sigma=None):
        _check_baseline_size(min_baseline_size)
        values = _valid_series(baseline, "baseline", min_baseline_size)
        if target is None:
            target = float(values.mean())
        if sigma is None:
            _, sigma = estimate_baseline_stats(baseline, scale_method)
        return cls(target, sigma, lam, width, exact_limits, baseline.index[-1])

    def update(self, timestamp, value):
        """Advance the weighted mean and return limits and alarm event."""
        stamp, number = _timestamp_value(timestamp, value, self.last_timestamp)
        next_ewma = self.lam * number + (1 - self.lam) * self.ewma
        time = self.n_updates + 1
        factor = self.lam / (2 - self.lam)
        if self.exact_limits:
            factor *= 1 - (1 - self.lam) ** (2 * time)
        distance = self.width * self.sigma * np.sqrt(factor)
        lower, upper = self.target - distance, self.target + distance
        alarm_lower, alarm_upper = next_ewma < lower, next_ewma > upper
        event_lower = alarm_lower and not self.alarm_lower
        event_upper = alarm_upper and not self.alarm_upper
        self.ewma, self.n_updates, self.last_timestamp = next_ewma, time, stamp
        self.alarm_lower, self.alarm_upper = alarm_lower, alarm_upper
        return {"value": number, "ewma": next_ewma, "lcl": lower, "ucl": upper,
                "alarm_lower": alarm_lower, "alarm_upper": alarm_upper,
                "alarm": alarm_lower or alarm_upper,
                "alarm_event_lower": event_lower, "alarm_event_upper": event_upper,
                "alarm_event": event_lower or event_upper}


def cusum_detect(
    baseline: pd.Series, monitoring: pd.Series, target=None, sigma=None,
    scale_method="std", k=0.5, h=5.0, min_baseline_size=30,
) -> CusumResult:
    """Monitor two-sided standardized mean shifts without resetting on alarm.

    The baseline estimates remain fixed. Inputs should be independent after
    any trend, seasonality, or autocorrelation has been addressed.
    """
    _inputs(baseline, monitoring, target, sigma, scale_method, min_baseline_size)
    monitor = CusumMonitor.from_baseline(baseline, scale_method, k, h,
                                        min_baseline_size, target, sigma)
    rows = [monitor.update(stamp, value) for stamp, value in monitoring.items()]
    return CusumResult(monitor.target, monitor.sigma, monitor.k, monitor.h,
                       pd.DataFrame(rows, index=monitoring.index))


def ewma_chart(
    baseline: pd.Series, monitoring: pd.Series, target=None, sigma=None,
    scale_method="std", lam=0.2, width=3.0, exact_limits=True,
    min_baseline_size=30,
) -> EwmaResult:
    """Monitor an exponentially weighted mean with fixed baseline limits."""
    _inputs(baseline, monitoring, target, sigma, scale_method, min_baseline_size)
    monitor = EwmaMonitor.from_baseline(baseline, scale_method, lam, width,
                                       exact_limits, min_baseline_size, target, sigma)
    rows = [monitor.update(stamp, value) for stamp, value in monitoring.items()]
    return EwmaResult(monitor.target, monitor.sigma, monitor.lam, monitor.width,
                      monitor.exact_limits, pd.DataFrame(rows, index=monitoring.index))
