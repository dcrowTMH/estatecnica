import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from estatecnica.tabular import TrendDetrender


class TrendDetrenderTests(unittest.TestCase):
    def test_future_dates_keep_training_origin_and_inverse(self):
        dates = pd.date_range("2024-01-01", periods=13, freq="D")
        frame = pd.DataFrame({"value": 3 + 2 * np.arange(13)}, index=dates)
        train, future = frame.iloc[:10], frame.iloc[10:]
        detrend = TrendDetrender().fit(train)
        residual = detrend.transform(future)
        np.testing.assert_allclose(residual.value, 0, atol=1e-10)
        pd.testing.assert_frame_equal(detrend.inverse_transform(residual), future,
                                      check_dtype=False)
        self.assertEqual(clone(TrendDetrender()).degree, 1)

    def test_numeric_time_column_and_validation(self):
        frame = pd.DataFrame({"time": np.arange(10), "value": 3 + 2 * np.arange(10)})
        future = pd.DataFrame({"time": [10, 11], "value": [23, 25]})
        model = TrendDetrender(time_col="time").fit(frame)
        result = model.transform(future)
        self.assertEqual(result.time.tolist(), [10, 11])
        np.testing.assert_allclose(result.value, 0, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "increasing"):
            model.transform(future.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
