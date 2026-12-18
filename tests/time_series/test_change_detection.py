import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.time_series import (
    CusumMonitor, EwmaMonitor, baseline_diagnostics, calibrate_cusum_limit,
    cusum_detect, estimate_baseline_stats, evaluate_online_alarms, ewma_chart,
)
from estatecnica.time_series.plotting import plot_cusum_chart, plot_ewma_chart
from estatecnica.time_series.simulation import generate_mean_shift_series


class ChangeDetectionTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2024-01-01", periods=9, freq="D")
        self.baseline = pd.Series([0.0, 1.0, -1.0, 0.0], index=dates[:4])
        self.monitoring = pd.Series([1.0, 1.0, 1.0, 1.0, -2.0], index=dates[4:])

    def tearDown(self):
        plt.close("all")

    def test_cusum_trace_alarm_and_evaluation(self):
        result = cusum_detect(self.baseline, self.monitoring, sigma=1, k=0.5,
                              h=1, min_baseline_size=4)
        np.testing.assert_allclose(result.table.cusum_pos.iloc[:4], [0.5, 1, 1.5, 2])
        self.assertEqual(result.first_alarm, self.monitoring.index[2])
        self.assertEqual(result.alarm_indices.tolist(), self.monitoring.index[2:].tolist())
        self.assertEqual(result.alarm_event_indices.tolist(),
                         [self.monitoring.index[2], self.monitoring.index[4]])
        evaluation = evaluate_online_alarms(result, self.monitoring.index[1])
        self.assertEqual(evaluation["detection_delay_steps"], 1)
        self.assertEqual(evaluation["false_alarms_before"], 0)
        self.assertEqual(evaluation["detection_delay_elapsed"], pd.Timedelta(days=1))
        self.assertIsNotNone(plot_cusum_chart(result, show=False))

    def test_ewma_exact_limits_and_no_change_evaluation(self):
        result = ewma_chart(self.baseline, self.monitoring, sigma=1, lam=0.5,
                            width=1, exact_limits=True, min_baseline_size=4)
        self.assertAlmostEqual(result.table.ewma.iloc[0], 0.5)
        self.assertAlmostEqual(result.table.ucl.iloc[0], 0.5)
        self.assertLess(result.table.ucl.iloc[0], result.table.ucl.iloc[1])
        asymptotic = ewma_chart(self.baseline, self.monitoring, sigma=1, lam=0.5,
                                width=1, exact_limits=False, min_baseline_size=4)
        self.assertAlmostEqual(asymptotic.table.ucl.iloc[0], 1 / np.sqrt(3))
        no_change = evaluate_online_alarms(result)
        self.assertFalse(no_change["detected"])
        self.assertEqual(no_change["false_alarms_before"], int(result.table.alarm_event.sum()))
        self.assertIsNotNone(plot_ewma_chart(result, show=False))

    def test_baseline_scale_and_input_contract(self):
        mean, sigma = estimate_baseline_stats(self.baseline)
        self.assertEqual(mean, 0)
        self.assertAlmostEqual(sigma, np.sqrt(2 / 3))
        self.assertGreater(estimate_baseline_stats(self.baseline, "moving_range")[1], 0)
        with self.assertRaisesRegex(ValueError, "unique, increasing"):
            cusum_detect(self.baseline.iloc[::-1], self.monitoring,
                         min_baseline_size=4)
        with self.assertRaisesRegex(ValueError, "after the baseline"):
            cusum_detect(self.baseline, self.baseline, min_baseline_size=4)
        with self.assertRaisesRegex(ValueError, "finite"):
            cusum_detect(self.baseline, self.monitoring.mask(self.monitoring == -2),
                         min_baseline_size=4)
        with self.assertRaisesRegex(ValueError, "positive"):
            ewma_chart(self.baseline, self.monitoring, sigma=0, min_baseline_size=4)
        with self.assertRaisesRegex(ValueError, "at least 30"):
            cusum_detect(self.baseline, self.monitoring)

    def test_live_updates_match_batch_and_preserve_state(self):
        batch = cusum_detect(self.baseline, self.monitoring, sigma=1, k=0.5,
                             h=1, min_baseline_size=4)
        live = CusumMonitor.from_baseline(self.baseline, k=0.5, h=1, sigma=1,
                                          min_baseline_size=4)
        rows = [live.update(date, value) for date, value in self.monitoring.items()]
        pd.testing.assert_frame_equal(batch.table, pd.DataFrame(rows, index=self.monitoring.index))
        self.assertEqual(live.cusum_pos, batch.table.cusum_pos.iloc[-1])
        with self.assertRaisesRegex(ValueError, "after the previous"):
            live.update(self.monitoring.index[-1], 1)
        ewma_batch = ewma_chart(self.baseline, self.monitoring, sigma=1,
                                min_baseline_size=4)
        ewma_live = EwmaMonitor.from_baseline(self.baseline, sigma=1,
                                              min_baseline_size=4)
        ewma_rows = [ewma_live.update(date, value) for date, value in self.monitoring.items()]
        pd.testing.assert_frame_equal(ewma_batch.table,
                                      pd.DataFrame(ewma_rows, index=self.monitoring.index))

    def test_calibration_and_baseline_diagnostics(self):
        baseline = generate_mean_shift_series(60, change_at=40, shift=0, seed=5)
        diagnostic = baseline_diagnostics(baseline)
        self.assertEqual(diagnostic["n_observations"], 60)
        self.assertIn("ljung_box_pvalue", diagnostic)
        first = calibrate_cusum_limit(baseline, horizon=40, n_simulations=200,
                                      random_state=3)
        second = calibrate_cusum_limit(baseline, horizon=40, n_simulations=200,
                                       random_state=3)
        self.assertEqual(first, second)
        self.assertGreater(first.h, 0)
        self.assertLessEqual(first.estimated_false_signal_probability, 0.05)

    def test_elapsed_delay_uses_timestamps(self):
        dates = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-15"])
        monitoring = pd.Series([0.0, 1.0, 2.0], index=dates)
        result = cusum_detect(self.baseline, monitoring, sigma=1, k=0,
                              h=2, min_baseline_size=4)
        metrics = evaluate_online_alarms(result, dates[1])
        self.assertEqual(metrics["detection_delay_steps"], 1)
        self.assertEqual(metrics["detection_delay_elapsed"], pd.Timedelta(days=7))

    def test_persistent_prechange_alarm_is_detected_at_change(self):
        result = cusum_detect(self.baseline, self.monitoring, sigma=1, k=0,
                              h=1, min_baseline_size=4)
        change = self.monitoring.index[3]
        metrics = evaluate_online_alarms(result, change)
        self.assertEqual(metrics["first_detection"], change)
        self.assertEqual(metrics["detection_delay_steps"], 0)
        self.assertEqual(metrics["detection_delay_elapsed"], pd.Timedelta(0))
        self.assertEqual(metrics["false_alarms_before"], 1)

    def test_seeded_mean_shift_generation_and_detection(self):
        first = generate_mean_shift_series(120, change_at=60, shift=2.0, seed=7)
        second = generate_mean_shift_series(120, change_at=60, shift=2.0, seed=7)
        pd.testing.assert_series_equal(first, second)
        result = cusum_detect(first.iloc[:40], first.iloc[40:], k=0.5, h=5)
        evaluation = evaluate_online_alarms(result, first.index[60])
        self.assertTrue(evaluation["detected"])
        self.assertGreaterEqual(evaluation["detection_delay_steps"], 0)


if __name__ == "__main__":
    unittest.main()
