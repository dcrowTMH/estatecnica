import unittest

import numpy as np
import pandas as pd

from estatecnica.tabular import fit_ols_summary, regression_metrics


class RegressionTests(unittest.TestCase):
    def test_ols_fit_summary_and_heldout_metrics(self):
        X = pd.DataFrame({"x": np.arange(10, dtype=float)})
        y = pd.Series(3 + 2 * X.x)
        summary = fit_ols_summary(X, y)
        self.assertAlmostEqual(summary.coefficients.loc["x", "estimate"], 2)
        self.assertAlmostEqual(summary.adjusted_r_squared, 1)
        self.assertEqual(summary.covariance.index.tolist(), ["const", "x"])
        np.testing.assert_allclose(np.diag(summary.covariance),
                                   summary.coefficients.std_error.to_numpy()**2)
        metrics = regression_metrics([0., 2., 4.], [1., 2., 3.])
        self.assertTrue(np.isnan(metrics["mape"]))
        self.assertNotIn("adjusted_r_squared", metrics)
        omitted = regression_metrics([0., 2., 4.], [1., 2., 3.], mape_zero="omit")
        self.assertEqual(omitted["mape_omitted_zero_count"], 1)
        with self.assertRaisesRegex(ValueError, "undefined"):
            regression_metrics([0., 2.], [1., 2.], mape_zero="raise")


if __name__ == "__main__":
    unittest.main()
