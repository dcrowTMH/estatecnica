import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline

from estatecnica.tabular import (
    OutlierClipper, add_outlier_flags, cross_validate_classifier,
    generalized_esd_test, grubbs_test, make_logistic_classifier,
    outlier_flags, outlier_report,
)
from estatecnica.tabular.plotting import plot_outlier_boxplot, plot_outlier_qq


class OutlierTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_iqr_report_flags_and_clipper_use_training_bounds(self):
        train = pd.DataFrame({"amount": [1, 2, 3, 4, 5]}, index=list("abcde"))
        future = pd.DataFrame({"amount": [100, 2]}, index=["f", "g"])
        report = outlier_report(train)
        self.assertEqual(report.loc["amount", "upper"], 7.0)
        self.assertFalse(outlier_flags(train)["amount"].any())
        clipper = OutlierClipper().fit(train)
        clipped = clipper.transform(future)
        self.assertEqual(clipped.loc["f", "amount"], 7.0)
        self.assertTrue(clipped.index.equals(future.index))
        self.assertEqual(future.loc["f", "amount"], 100)
        flagged = pd.DataFrame({"amount": [1, 2, 3, 4, 100]})
        self.assertTrue(add_outlier_flags(flagged).loc[4, "amount_outlier"])

    def test_zero_spread_and_invalid_input(self):
        frame = pd.DataFrame({"x": [1, 1, 1, 100]})
        self.assertEqual(outlier_report(frame, method="mad").loc["x", "status"], "zero_spread")
        self.assertFalse(outlier_flags(frame, method="mad")["x"].any())
        with self.assertRaisesRegex(ValueError, "finite"):
            outlier_report(pd.DataFrame({"x": [1, np.nan]}))
        with self.assertRaisesRegex(ValueError, "same order"):
            OutlierClipper().fit(pd.DataFrame({"x": [1, 2, 3]})).transform(
                pd.DataFrame({"y": [1, 2, 3]})
            )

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

    def test_plots_and_pipeline(self):
        self.assertIsNotNone(plot_outlier_boxplot([1, 2, 3, 20], show=False))
        self.assertIsNotNone(plot_outlier_qq([1, 2, 3, 20], show=False))
        X, y = make_classification(n_samples=45, n_features=4, n_informative=3,
                                   n_redundant=0, random_state=2)
        model = Pipeline([
            ("clipper", OutlierClipper()),
            ("classifier", make_logistic_classifier()),
        ])
        scores = cross_validate_classifier(model, X, y, cv=3)
        self.assertEqual(len(scores), 3)


if __name__ == "__main__":
    unittest.main()
