"""Rubin pooling math and stochastic numeric OLS imputation."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (fit_ols_summary, plot_pooled_ols_intervals,
                                 pool_multiple_imputation_ols)
from estatecnica.tabular.multiple_imputation import _pool_ols_coefficients


class MultipleImputationTests(unittest.TestCase):
    def test_pooling_variance_and_small_sample_df(self):
        estimates = np.array([[1.], [2.], [3.]])
        variances = np.full_like(estimates, 0.25)
        result = _pool_ols_coefficients(estimates, variances, ["x"], 20, 0.05)
        self.assertAlmostEqual(result.loc["x", "estimate"], 2)
        self.assertAlmostEqual(result.loc["x", "within_variance"], 0.25)
        self.assertAlmostEqual(result.loc["x", "between_variance"], 1)
        self.assertAlmostEqual(result.loc["x", "total_variance"], 0.25 + 4/3)
        self.assertLess(result.loc["x", "df"], 20)
        self.assertTrue(0 < result.loc["x", "fraction_missing_information"] < 1)
        same = _pool_ols_coefficients(np.ones((3, 1)), variances, ["x"], 20, 0.05)
        self.assertAlmostEqual(same.loc["x", "between_variance"], 0)
        self.assertAlmostEqual(same.loc["x", "std_error"], 0.5)

    def test_stochastic_imputation_preserves_inputs_and_returns_audit(self):
        rng = np.random.default_rng(81)
        n = 140
        x = rng.normal(size=n)
        z = 0.5*x + rng.normal(size=n)
        y = pd.Series(2 + 1.5*x - 0.7*z + rng.normal(scale=0.5, size=n))
        X = pd.DataFrame({"x": x, "z": z})
        X.loc[rng.choice(n, size=32, replace=False), "x"] = np.nan
        original = X.copy(deep=True)
        pooled = pool_multiple_imputation_ols(X, y, n_imputations=5,
                                              max_iter=4, random_state=7)
        self.assertTrue(X.equals(original))
        self.assertEqual(pooled.n_imputations, 5)
        self.assertEqual(pooled.n_observations, n)
        self.assertEqual(pooled.missing_counts.loc["x"], 32)
        self.assertEqual(len(pooled.per_imputation), 15)
        self.assertAlmostEqual(pooled.coefficients.loc["x", "estimate"], 1.5, delta=0.35)
        self.assertGreater(pooled.coefficients.loc["x", "between_variance"], 0)
        self.assertGreater(pooled.coefficients.loc["x", "total_variance"],
                           pooled.coefficients.loc["x", "within_variance"])
        repeated = pool_multiple_imputation_ols(X, y, n_imputations=5,
                                                max_iter=4, random_state=7)
        pd.testing.assert_frame_equal(pooled.coefficients, repeated.coefficients)
        complete_rows = X.dropna().index
        complete_case = fit_ols_summary(X.loc[complete_rows], y.loc[complete_rows])
        ax = plot_pooled_ols_intervals(pooled, complete_case, show=False)
        self.assertTrue(ax.has_data())
        plt.close("all")

    def test_reject_unusable_inputs(self):
        X = pd.DataFrame({"x": [1., np.nan, 3., 4.], "z": [2., 3., 4., 5.]})
        y = pd.Series([2., 4., 6., 8.])
        with self.assertRaisesRegex(ValueError, "complete"):
            pool_multiple_imputation_ols(X, y.mask(y.index == 0))
        with self.assertRaisesRegex(ValueError, "at least one missing"):
            pool_multiple_imputation_ols(X.fillna(2), y)
        with self.assertRaisesRegex(ValueError, "observed"):
            pool_multiple_imputation_ols(X.assign(z=np.nan), y)
        with self.assertRaisesRegex(ValueError, "n_imputations"):
            pool_multiple_imputation_ols(X, y, n_imputations=1)


if __name__ == "__main__":
    unittest.main()
