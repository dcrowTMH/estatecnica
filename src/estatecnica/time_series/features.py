"""Time-coordinate-aware features and future date construction."""

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset


def _valid_index(index):
    if (not isinstance(index, pd.DatetimeIndex) or len(index) == 0 or
            index.hasnans or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("index must be a nonempty, unique, increasing DatetimeIndex")


def make_fourier_features(index, period, order=3, basis="elapsed",
                          origin=None, start_position=0) -> pd.DataFrame:
    """Build harmonics using calendar elapsed time or observation positions.

    For ``basis='elapsed'``, ``period`` is a positive Timedelta and ``origin``
    anchors the phase across chunks. For ``basis='observations'``, ``period``
    is a positive number of rows; set ``start_position`` for later chunks.
    """
    _valid_index(index)
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    if basis == "elapsed":
        if not isinstance(period, (str, pd.Timedelta, np.timedelta64)):
            raise ValueError("elapsed period must be a positive Timedelta")
        duration = pd.Timedelta(period)
        if pd.isna(duration) or duration <= pd.Timedelta(0):
            raise ValueError("elapsed period must be a positive Timedelta")
        anchor = index[0] if origin is None else pd.Timestamp(origin)
        if pd.isna(anchor):
            raise ValueError("origin must be a valid timestamp")
        try:
            coordinate = (index - anchor) / duration
        except (TypeError, ValueError) as exc:
            raise ValueError("origin and index must have compatible time zones") from exc
    elif basis == "observations":
        if not isinstance(period, (int, float)) or isinstance(period, bool) or not np.isfinite(period) or period <= 0:
            raise ValueError("observation period must be positive and finite")
        if not isinstance(start_position, int) or isinstance(start_position, bool) or start_position < 0:
            raise ValueError("start_position must be a nonnegative integer")
        coordinate = (start_position + np.arange(len(index))) / period
    else:
        raise ValueError("basis must be 'elapsed' or 'observations'")
    angle = 2 * np.pi * np.asarray(coordinate, dtype=float)
    return pd.DataFrame({
        name: values for harmonic in range(1, order + 1)
        for name, values in ((f"sin_{harmonic}", np.sin(harmonic * angle)),
                             (f"cos_{harmonic}", np.cos(harmonic * angle)))
    }, index=index)


def future_time_index(history_index, steps, frequency=None) -> pd.DatetimeIndex:
    """Build future timestamps only when a frequency is known or supplied."""
    _valid_index(history_index)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    frequency = history_index.freq if frequency is None else frequency
    if frequency is None:
        raise ValueError("frequency is required for an irregular or frequency-free index")
    try:
        offset = to_offset(frequency)
        result = pd.date_range(start=history_index[-1], periods=steps + 1, freq=offset)[1:]
    except (TypeError, ValueError) as exc:
        raise ValueError("frequency must be a valid pandas frequency") from exc
    if len(result) != steps or result[0] <= history_index[-1]:
        raise ValueError("frequency must advance time")
    return result
