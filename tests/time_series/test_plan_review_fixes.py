import unittest

import numpy as np
import pandas as pd

from estatecnica.time_series import (
    future_time_index, make_fourier_features, rolling_origin_folds,
)


class TimeCoordinateTests(unittest.TestCase):
    def test_fourier_elapsed_and_observation_periods_differ_on_irregular_dates(self):
        dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-12"])
        elapsed = make_fourier_features(dates, "7D", basis="elapsed", origin=dates[0])
        observed = make_fourier_features(dates, 7, basis="observations")
        self.assertNotAlmostEqual(elapsed.iloc[1].sin_1, observed.iloc[1].sin_1)
        later = make_fourier_features(dates[2:], "7D", origin=dates[0])
        pd.testing.assert_frame_equal(later, elapsed.iloc[2:])
        later_rows = make_fourier_features(dates[2:], 7, basis="observations",
                                           start_position=2)
        pd.testing.assert_frame_equal(later_rows, observed.iloc[2:])

    def test_future_dates_require_known_frequency(self):
        regular = pd.date_range("2024-01-01", periods=4, freq="B")
        self.assertEqual(future_time_index(regular, 2).tolist(),
                         pd.to_datetime(["2024-01-05", "2024-01-08"]).tolist())
        irregular = pd.DatetimeIndex(regular.delete(1))
        with self.assertRaisesRegex(ValueError, "frequency is required"):
            future_time_index(irregular, 2)
        self.assertEqual(len(future_time_index(irregular, 2, frequency="B")), 2)

    def test_rolling_origin_gap_excludes_adjacent_rows(self):
        folds = rolling_origin_folds(np.arange(12), 5, horizon=2, step=2, gap=1)
        self.assertEqual(folds[0][0].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(folds[0][1].tolist(), [6, 7])
        self.assertEqual(folds[1][0].tolist(), [0, 1, 2, 3, 4, 5, 6])
        sliding = rolling_origin_folds(np.arange(12), 5, 2, step=2, gap=1,
                                       expanding=False)
        self.assertEqual(sliding[1][0].tolist(), [2, 3, 4, 5, 6])


if __name__ == "__main__":
    unittest.main()
