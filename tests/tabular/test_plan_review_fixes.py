import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from estatecnica.tabular import conformal_regression_intervals, missingness_associations


class PlanReviewFixTests(unittest.TestCase):
    def test_missingness_reports_association_without_mechanism_label(self):
        X = pd.DataFrame({
            "salary": [np.nan] * 20 + list(range(20)),
            "age": list(range(20)) + list(range(40, 60)),
            "group": ["younger"] * 20 + ["older"] * 20,
        })
        result = missingness_associations(X, "salary").set_index("feature")
        self.assertLess(result.loc["age", "p_value_holm"], 0.05)
        self.assertLess(result.loc["group", "p_value_holm"], 0.05)
        self.assertEqual(result.loc["age", "test"], "welch")
        self.assertNotIn("mechanism", result.columns)
        with self.assertRaisesRegex(ValueError, "both missing and observed"):
            missingness_associations(X.fillna(0), "salary")

    def test_conformal_uses_finite_sample_order_statistic(self):
        X_train = pd.DataFrame({"x": [0., 1., 2., 3.]}, index=range(4))
        y_train = pd.Series([0., 1., 2., 3.], index=X_train.index)
        model = LinearRegression().fit(X_train, y_train)
        X_cal = pd.DataFrame({"x": np.arange(10., 29.)}, index=range(10, 29))
        errors = np.arange(1., 20.)
        y_cal = pd.Series(model.predict(X_cal) + errors, index=X_cal.index)
        X_test = pd.DataFrame({"x": [30.]}, index=[30])
        result = conformal_regression_intervals(model, X_cal, y_cal, X_test, alpha=0.1)
        self.assertEqual(result.index.tolist(), [30])
        self.assertAlmostEqual(result.loc[30, "width"], 36.)
        self.assertAlmostEqual(result.loc[30, "prediction"], 30.)
        default_index_test = pd.DataFrame({"x": [30.]})
        self.assertEqual(len(conformal_regression_intervals(
            model, X_cal.reset_index(drop=True), y_cal.reset_index(drop=True),
            default_index_test,
        )), 1)
        with self.assertRaisesRegex(ValueError, "too small"):
            conformal_regression_intervals(model, X_cal.iloc[:3], y_cal.iloc[:3],
                                           X_test, alpha=0.1)


if __name__ == "__main__":
    unittest.main()
