"""Rubin pooling math and stochastic numeric OLS imputation."""

import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (fit_ols_summary, plot_ols_sensitivity,
                                 plot_pooled_ols_intervals,
                                 pool_multiple_imputation_ols,
                                 sensitivity_multiple_imputation_ols)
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

    def test_sensitivity_reuses_draws_and_shifts_only_missing_cells(self):
        rng = np.random.default_rng(92)
        n = 85
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        X = pd.DataFrame({"x": x, "z": z})
        X.loc[::5, "x"] = np.nan
        X.loc[2::7, "z"] = np.nan
        y = pd.Series(1 + 1.7*x - 0.4*z + rng.normal(scale=0.6, size=n))
        original = X.copy(deep=True)
        draws = []
        real_fit = fit_ols_summary

        def capture_fit(predictors, outcome, **kwargs):
            draws.append(predictors.copy(deep=True))
            return real_fit(predictors, outcome, **kwargs)

        with patch("estatecnica.tabular.multiple_imputation.fit_ols_summary",
                   side_effect=capture_fit):
            result = sensitivity_multiple_imputation_ols(
                X, y, "x", [2.0, -2.0], n_imputations=4,
                max_iter=3, random_state=13)
        self.assertTrue(X.equals(original))
        self.assertEqual(result.deltas, (-2.0, 0.0, 2.0))
        self.assertEqual(result.missing_count, 17)
        self.assertEqual(len(result.per_imputation), 4 * 3 * 3)
        for offset in range(0, len(draws), 3):
            low, baseline, high = (draws[offset + index] for index in range(3))
            np.testing.assert_allclose(
                low.loc[X.x.isna(), "x"], baseline.loc[X.x.isna(), "x"] - 2)
            np.testing.assert_allclose(
                high.loc[X.x.isna(), "x"], baseline.loc[X.x.isna(), "x"] + 2)
            pd.testing.assert_series_equal(low["z"], baseline["z"])
            pd.testing.assert_series_equal(high["z"], baseline["z"])
            np.testing.assert_allclose(high.loc[X.x.notna(), "x"], X.loc[X.x.notna(), "x"])
        baseline = pool_multiple_imputation_ols(X, y, n_imputations=4,
                                                max_iter=3, random_state=13)
        at_zero = result.coefficients.loc[result.coefficients.delta == 0].set_index("term")
        pd.testing.assert_frame_equal(at_zero[baseline.coefficients.columns],
                                      baseline.coefficients, check_names=False)
        estimates = result.coefficients.loc[result.coefficients.term == "x", "estimate"]
        self.assertGreater(estimates.max() - estimates.min(), 0.01)
        ax = plot_ols_sensitivity(result, "x", show=False)
        self.assertTrue(ax.has_data())
        plt.close("all")

    def test_sensitivity_rejects_invalid_scenarios(self):
        X = pd.DataFrame({"x": [1., np.nan, 3., 4., 5., 6.],
                          "z": [2., 3., 4., 5., 6., 7.]})
        y = pd.Series([2., 4., 5., 8., 9., 12.])
        for column, deltas, message in [
                ("unknown", [1], "column"),
                ("z", [1], "missing"),
                ("x", [0], "nonzero"),
                ("x", [1, 1], "unique"),
                ("x", [float("nan")], "finite"),
                ("x", 1, "one-dimensional")]:
            with self.subTest(column=column, deltas=deltas):
                with self.assertRaisesRegex(ValueError, message):
                    sensitivity_multiple_imputation_ols(X, y, column, deltas)


if __name__ == "__main__":
    unittest.main()
