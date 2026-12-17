import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from estatecnica.tabular import generalized_esd_test, grubbs_test, outlier_flags, outlier_report
from estatecnica.tabular.plotting import plot_outlier_boxplot, plot_outlier_qq


class OutlierTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_outlier_plots_return_axes(self):
        self.assertIsNotNone(plot_outlier_boxplot([1, 2, 3, 20], show=False))
        self.assertIsNotNone(plot_outlier_qq([1, 2, 3, 20], show=False))

    def test_zero_spread_and_invalid_input(self):
        frame = pd.DataFrame({"x": [1, 1, 1, 100]})
        self.assertEqual(outlier_report(frame, method="mad").loc["x", "status"], "zero_spread")
        self.assertFalse(outlier_flags(frame, method="mad")["x"].any())
        with self.assertRaisesRegex(ValueError, "finite"):
            outlier_report(pd.DataFrame({"x": [1, np.nan]}))

    def test_grubbs_reference_and_esd_rosner_reference(self):
        sample = pd.Series(
            [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57],
            index=list("abcdefgh"),
        )
        result = grubbs_test(sample)
        self.assertTrue(result.is_outlier)
        self.assertEqual(result.index, "h")
        self.assertGreater(result.statistic, result.critical_value)
        rosner = pd.Series([
            -0.25, 0.68, 0.94, 1.15, 1.20, 1.26, 1.26,
            1.34, 1.38, 1.43, 1.49, 1.49, 1.55, 1.56,
            1.58, 1.65, 1.69, 1.70, 1.76, 1.77, 1.81,
            1.91, 1.94, 1.96, 1.99, 2.06, 2.09, 2.10,
            2.14, 2.15, 2.23, 2.24, 2.26, 2.35, 2.37,
            2.40, 2.47, 2.54, 2.62, 2.64, 2.90, 2.92,
            2.92, 2.93, 3.21, 3.26, 3.30, 3.59, 3.68,
            4.30, 4.64, 5.34, 5.42, 6.01,
        ], index=np.arange(100, 154))
        esd = generalized_esd_test(rosner, max_outliers=10)
        self.assertEqual(esd.n_outliers, 3)
        self.assertEqual(esd.mask.sum(), 3)
        self.assertTrue(esd.mask.index.equals(rosner.index))
        self.assertEqual(esd.steps.loc[2, "step"], 3)


if __name__ == "__main__":
    unittest.main()
