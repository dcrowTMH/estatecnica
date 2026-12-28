"""Rubin pooling math and stochastic numeric OLS imputation."""

import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (fit_ols_summary, plot_mixed_imputation_trace,
                                 plot_ols_sensitivity,
                                 plot_pooled_ols_intervals,
                                 pool_categorical_imputation_ols,
                                 pool_mixed_imputation_ols,
                                 pool_multiple_imputation_ols,
                                 pooled_ols_wald_test,
                                 test_pooled_categorical_factor,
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
        self.assertEqual(len(pooled.per_imputation_covariance), 5)
        self.assertEqual(pooled_ols_wald_test(pooled, ["x", "z"]).df_num, 2)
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

    def test_categorical_imputation_pools_multilevel_ols(self):
        rng = np.random.default_rng(38)
        n = 250
        z = rng.normal(size=n)
        category = rng.choice(["A", "B", "C"], size=n, p=[0.4, 0.35, 0.25])
        y = pd.Series(1 + 0.6*z + 1.5*(category == "B")
                      - 0.9*(category == "C") + rng.normal(scale=0.8, size=n))
        X = pd.DataFrame({"z": z, "group": category.astype(object)})
        X.loc[rng.choice(n, size=55, replace=False), "group"] = None
        original = X.copy(deep=True)
        designs = []
        real_fit = fit_ols_summary

        def capture_fit(predictors, outcome, **kwargs):
            designs.append(predictors.copy(deep=True))
            return real_fit(predictors, outcome, **kwargs)

        with patch("estatecnica.tabular.multiple_imputation.fit_ols_summary",
                   side_effect=capture_fit):
            result = pool_categorical_imputation_ols(
                X, y, "group", reference="A", n_imputations=6, random_state=9)
        self.assertTrue(X.equals(original))
        self.assertEqual(result.levels, ("A", "B", "C"))
        self.assertEqual(result.missing_counts.loc["group"], 55)
        self.assertTrue((result.imputed_counts.groupby("imputation")
                         .imputed_count.sum() == 55).all())
        self.assertEqual(result.coefficients.index.tolist(),
                         ["const", "z", "group[B]", "group[C]"])
        self.assertAlmostEqual(result.coefficients.loc["group[B]", "estimate"],
                               1.5, delta=0.45)
        self.assertAlmostEqual(result.coefficients.loc["group[C]", "estimate"],
                               -0.9, delta=0.45)
        self.assertGreater(result.coefficients.loc["group[B]", "between_variance"], 0)
        for design in designs:
            for level in ("B", "C"):
                np.testing.assert_array_equal(
                    design.loc[X.group.notna(), f"group[{level}]"],
                    (X.loc[X.group.notna(), "group"] == level).astype(float))
        repeated = pool_categorical_imputation_ols(
            X, y, "group", reference="A", n_imputations=6, random_state=9)
        pd.testing.assert_frame_equal(result.coefficients, repeated.coefficients)
        ax = plot_pooled_ols_intervals(result, show=False)
        self.assertTrue(ax.has_data())
        plt.close("all")

    def test_categorical_imputation_handles_binary_and_rejects_bad_inputs(self):
        rng = np.random.default_rng(40)
        n = 110
        group = rng.choice(["no", "yes"], size=n)
        z = rng.normal(size=n)
        y = pd.Series(2 + z + 1.2*(group == "yes") + rng.normal(size=n))
        X = pd.DataFrame({"group": group.astype(object), "z": z})
        X.loc[::4, "group"] = None
        result = pool_categorical_imputation_ols(X, y, "group", n_imputations=4)
        self.assertEqual(result.levels, ("no", "yes"))
        self.assertIn("group[yes]", result.coefficients.index)
        without_numeric = pool_categorical_imputation_ols(
            X[["group"]], y, "group", n_imputations=4)
        self.assertEqual(without_numeric.coefficients.index.tolist(),
                         ["const", "group[yes]"])
        with self.assertRaisesRegex(ValueError, "reference"):
            pool_categorical_imputation_ols(X, y, "group", reference="unknown")
        with self.assertRaisesRegex(ValueError, "complete"):
            pool_categorical_imputation_ols(X.assign(z=X.z.mask(X.index == 1)), y,
                                            "group")
        with self.assertRaisesRegex(ValueError, "two observed"):
            pool_categorical_imputation_ols(X.assign(group=["no" if value is not None
                                                           else None for value in X.group]),
                                            y, "group")

    def test_mixed_imputation_preserves_observed_cells_and_pools(self):
        rng = np.random.default_rng(74)
        n = 180
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        group = rng.choice(["A", "B", "C"], size=n, p=[0.4, 0.35, 0.25])
        y = pd.Series(2 + 1.2*x - 0.6*z + 1.3*(group == "B")
                      - 0.8*(group == "C") + rng.normal(scale=0.8, size=n))
        X = pd.DataFrame({"x": x, "z": z, "group": group.astype(object)})
        X.loc[rng.choice(n, 34, replace=False), "x"] = np.nan
        X.loc[rng.choice(n, 25, replace=False), "z"] = np.nan
        X.loc[rng.choice(n, 30, replace=False), "group"] = None
        original = X.copy(deep=True)
        designs = []
        real_fit = fit_ols_summary

        def capture_fit(predictors, outcome, **kwargs):
            designs.append(predictors.copy(deep=True))
            return real_fit(predictors, outcome, **kwargs)

        with patch("estatecnica.tabular.multiple_imputation.fit_ols_summary",
                   side_effect=capture_fit):
            result = pool_mixed_imputation_ols(
                X, y, "group", reference="A", n_imputations=4,
                n_cycles=3, random_state=12)
        self.assertTrue(X.equals(original))
        self.assertEqual(result.coefficients.index.tolist(),
                         ["const", "x", "z", "group[B]", "group[C]"])
        self.assertEqual(test_pooled_categorical_factor(result, "group").df_num, 2)
        self.assertEqual(result.missing_counts.to_dict(),
                         {"x": 34, "z": 25, "group": 30})
        self.assertTrue((result.imputed_counts.groupby("imputation")
                         .imputed_count.sum() == 30).all())
        self.assertEqual(len(result.numeric_imputed_means), 8)
        self.assertEqual(len(result.chain_trace), 4 * 4 * (2*2 + 3))
        initial_x = result.chain_trace.loc[
            (result.chain_trace.cycle == 0) &
            (result.chain_trace.variable == "x") &
            (result.chain_trace.statistic == "mean"), "value"]
        self.assertGreater(initial_x.nunique(), 1)
        final_x = result.chain_trace.loc[
            (result.chain_trace.cycle == 3) &
            (result.chain_trace.variable == "x") &
            (result.chain_trace.statistic == "mean"),
            ["imputation", "value"]].set_index("imputation")["value"]
        audit_x = result.numeric_imputed_means.loc[
            result.numeric_imputed_means.column == "x",
            ["imputation", "imputed_mean"]].set_index("imputation")["imputed_mean"]
        np.testing.assert_allclose(final_x.loc[audit_x.index], audit_x)
        final_b = result.chain_trace.loc[
            (result.chain_trace.cycle == 3) &
            (result.chain_trace.variable == "group[B]"),
            ["imputation", "value"]].set_index("imputation")["value"]
        counts_b = result.imputed_counts.loc[
            result.imputed_counts.level == "B",
            ["imputation", "imputed_count"]].set_index("imputation")["imputed_count"]
        np.testing.assert_allclose(final_b.loc[counts_b.index], counts_b / 30)
        for design in designs:
            for name in ("x", "z"):
                np.testing.assert_array_equal(design.loc[X[name].notna(), name],
                                              X.loc[X[name].notna(), name])
            for level in ("B", "C"):
                np.testing.assert_array_equal(
                    design.loc[X.group.notna(), f"group[{level}]"],
                    (X.loc[X.group.notna(), "group"] == level).astype(float))
        repeated = pool_mixed_imputation_ols(
            X, y, "group", reference="A", n_imputations=4,
            n_cycles=3, random_state=12)
        pd.testing.assert_frame_equal(result.coefficients, repeated.coefficients)
        pd.testing.assert_frame_equal(result.chain_trace, repeated.chain_trace)
        self.assertAlmostEqual(result.coefficients.loc["x", "estimate"], 1.2,
                               delta=0.45)
        ax = plot_pooled_ols_intervals(result, show=False)
        self.assertTrue(ax.has_data())
        trace_ax = plot_mixed_imputation_trace(result, "x", show=False)
        self.assertEqual(len(trace_ax.lines), 4)
        category_ax = plot_mixed_imputation_trace(
            result, "group[B]", statistic="proportion", show=False)
        self.assertEqual(len(category_ax.lines), 4)
        with self.assertRaisesRegex(ValueError, "trace"):
            plot_mixed_imputation_trace(result, "group[B]", show=False)
        plt.close("all")

    def test_mixed_imputation_rejects_missing_requirements(self):
        X = pd.DataFrame({"x": [1., 2., np.nan, 4., 5., 6., 7., 8.],
                          "group": ["A", "B", "A", "B", None, "A", "B", "A"]})
        y = pd.Series([2., 4., 3., 6., 7., 5., 9., 8.])
        for predictors, outcome, kwargs, message in [
                (X.assign(x=X.x.fillna(3)), y, {}, "incomplete numeric"),
                (X.assign(group=X.group.fillna("A")), y, {}, "missing values"),
                (X, y.mask(y.index == 0), {}, "complete"),
                (X, y, {"n_cycles": 1}, "n_cycles"),
                (X.assign(x=np.nan), y, {}, "observed finite")]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    pool_mixed_imputation_ols(predictors, outcome, "group", **kwargs)


if __name__ == "__main__":
    unittest.main()
