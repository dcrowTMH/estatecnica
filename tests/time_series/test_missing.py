"""Causal and explicitly noncausal time-series gap handling."""

import unittest

import numpy as np
import pandas as pd

from estatecnica.time_series import fill_time_series_gaps


class TimeSeriesMissingTests(unittest.TestCase):
    def test_causal_fill_does_not_look_ahead(self):
        index = pd.date_range("2025-01-01", periods=5, freq="D")
        series = pd.Series([2., np.nan, np.nan, 20., 30.], index=index)
        forward = fill_time_series_gaps(series, limit=1)
        self.assertEqual(forward.iloc[1], 2)
        self.assertTrue(pd.isna(forward.iloc[2]))
        trailing = fill_time_series_gaps(series, method="trailing_mean", window=2,
                                         limit=1)
        self.assertEqual(trailing.iloc[1], 2)
        self.assertTrue(pd.isna(trailing.iloc[2]))
        changed_future = series.copy()
        changed_future.iloc[3] = 1000
        self.assertEqual(fill_time_series_gaps(changed_future,
                                               method="trailing_mean").iloc[1], 2)

    def test_interpolation_requires_explicit_noncausal_choice(self):
        series = pd.Series([0., np.nan, 10.],
                           index=pd.date_range("2025-01-01", periods=3, freq="D"))
        with self.assertRaisesRegex(ValueError, "future values"):
            fill_time_series_gaps(series, method="interpolate")
        result = fill_time_series_gaps(series, method="interpolate",
                                       allow_noncausal=True)
        self.assertEqual(result.iloc[1], 5)
        with self.assertRaisesRegex(ValueError, "increasing"):
            fill_time_series_gaps(series.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
