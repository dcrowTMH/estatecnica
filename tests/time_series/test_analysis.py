import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

from estatecnica.time_series.analysis import TimeSeriesAnalyzer


class TimeSeriesAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.series = pd.Series(
            [float(2 * (index + 1)) for index in range(70)],
            index=pd.date_range("2024-01-01", periods=70, freq="D"),
            name="value",
        )
        self.analyzer = TimeSeriesAnalyzer(self.series)

    def test_basic_statistics_returns_summary(self):
        result = self.analyzer.basic_statistics()

        self.assertEqual(result["n_obs"], 70)
        self.assertEqual(result["min"], 2.0)
        self.assertEqual(result["max"], 140.0)

    def test_anova_helpers_return_numeric_results(self):
        day_result = self.analyzer.day_of_week_anova()
        month_result = self.analyzer.month_anova()

        self.assertIsNotNone(day_result)
        self.assertIsNotNone(month_result)
        self.assertIn("p_value", day_result)
        self.assertIn("f_stat", month_result)

    def test_time_and_lag_fits_return_regression_results(self):
        time_fit = self.analyzer.fit_time_trend()
        lag_fit = self.analyzer.fit_lag_regression()

        self.assertAlmostEqual(time_fit.slope, 2.0, places=6)
        self.assertGreater(lag_fit.slope, 0.0)
        self.assertEqual(len(time_fit.fitted), 70)

    def test_trend_analysis_returns_future_projection(self):
        result = self.analyzer.trend_analysis(
            window_size=10, polynomial_order=1, future_steps=5, show=False
        )

        self.assertEqual(len(result["result"].forecast), 5)
        self.assertEqual(len(result["result"].fitted), 70)

    @unittest.skipIf(find_spec("statsmodels") is None, "statsmodels is not installed")
    def test_autocorrelation_analysis_returns_order_suggestion(self):
        result = self.analyzer.autocorrelation_analysis(find_pq=True, show=False)

        self.assertIn("order_suggestion", result)
        self.assertGreaterEqual(result["n_lags"], 1)

    @unittest.skipIf(find_spec("statsmodels") is None, "statsmodels is not installed")
    def test_statsmodels_wrappers_return_results(self):
        suggestion = self.analyzer.suggest_arima_orders(max_lags=2)
        decomposition = self.analyzer.seasonal_decomposition(period=2, show=False)

        self.assertGreaterEqual(suggestion.n_lags_used, 1)
        self.assertIn("seasonal_strength", decomposition)

    @unittest.skipIf(find_spec("statsmodels") is None, "statsmodels is not installed")
    def test_adf_accepts_both_positional_significance_and_legacy_series(self):
        rng = np.random.default_rng(42)
        series = pd.Series(
            rng.normal(size=120),
            index=pd.date_range("2024-01-01", periods=120, freq="D"),
        )
        analyzer = TimeSeriesAnalyzer(series)

        self.assertEqual(
            analyzer.stationary_test_adf(0.01),
            analyzer.stationary_test_adf(significance=0.01),
        )
        self.assertEqual(
            analyzer.stationary_test_adf(series),
            analyzer.stationary_test_adf(ts=series),
        )
        with self.assertRaises(TypeError):
            analyzer.stationary_test_adf(0.01, significance=0.1)

    @unittest.skipIf(find_spec("statsmodels") is None, "statsmodels is not installed")
    def test_legacy_ljung_box_accepts_series(self):
        result = self.analyzer.autocorrelation_Ljung_box(self.series, lags=5)

        self.assertIn("lb_stat", result.columns)

    @unittest.skipIf(find_spec("statsmodels") is None, "statsmodels is not installed")
    def test_seasonal_strength_is_invariant_to_scale(self):
        values = np.sin(np.arange(120) * 2 * np.pi / 12)
        series = pd.Series(
            values, index=pd.date_range("2020-01-01", periods=120, freq="MS")
        )
        ordinary = TimeSeriesAnalyzer(series).seasonal_decomposition(period=12, show=False)
        scaled = TimeSeriesAnalyzer(series * 1e-5).seasonal_decomposition(
            period=12, show=False
        )

        self.assertAlmostEqual(ordinary["seasonal_strength"], 1.0)
        self.assertAlmostEqual(
            ordinary["seasonal_strength"], scaled["seasonal_strength"]
        )
        flat = TimeSeriesAnalyzer(series * 0).seasonal_decomposition(
            period=12, show=False
        )
        self.assertEqual(flat["seasonal_strength"], 0.0)


if __name__ == "__main__":
    unittest.main()
