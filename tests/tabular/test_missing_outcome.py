"""Missing continuous-outcome policies for pooled numeric OLS inference."""

import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (fit_ols_summary, plot_outcome_sensitivity,
                                 pool_missing_outcome_ols, pooled_ols_wald_test,
                                 sensitivity_missing_outcome_ols)


class MissingOutcomeTests(unittest.TestCase):
    def _sample_data(self):
        rng = np.random.default_rng(212)
        n = 150
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        true_y = 2 + 1.4*x - 0.7*z + rng.normal(scale=0.8, size=n)
        X = pd.DataFrame({"x": x, "z": z})
        y = pd.Series(true_y, name="outcome")
        auxiliary = pd.DataFrame({"surrogate": true_y + rng.normal(scale=0.7, size=n)})
        X.loc[::6, "x"] = np.nan
        y.loc[::5] = np.nan
        return X, y, auxiliary

    def test_both_analysis_policies_and_observed_values(self):
        X, y, auxiliary = self._sample_data()
        original_X, original_y = X.copy(deep=True), y.copy(deep=True)
        fits = []
        real_fit = fit_ols_summary

        def capture_fit(predictors, outcome, **kwargs):
            fits.append((predictors.copy(deep=True), outcome.copy(deep=True)))
            return real_fit(predictors, outcome, **kwargs)

        with patch("estatecnica.tabular.missing_outcome.fit_ols_summary",
                   side_effect=capture_fit):
            included = pool_missing_outcome_ols(
                X, y, analysis="include_imputed", auxiliary=auxiliary,
                n_imputations=4, max_iter=4, random_state=9)
        self.assertTrue(X.equals(original_X))
        self.assertTrue(y.equals(original_y))
        self.assertEqual(included.n_missing_outcome, 30)
        self.assertEqual(included.n_analyzed, len(y))
        self.assertEqual(included.auxiliary_columns, ("surrogate",))
        self.assertEqual(len(included.per_imputation_covariance), 4)
        self.assertEqual(len(included.imputed_outcome_summary), 4)
        self.assertGreater(included.imputed_outcome_summary.imputed_mean.std(), 0)
        self.assertEqual(pooled_ols_wald_test(included, ["x", "z"]).df_num, 2)
        for predictors, outcome in fits:
            self.assertEqual(len(outcome), len(y))
            self.assertEqual(predictors.columns.tolist(), X.columns.tolist())
            np.testing.assert_array_equal(outcome.loc[y.notna()], y.loc[y.notna()])
            for name in X.columns:
                np.testing.assert_array_equal(predictors.loc[X[name].notna(), name],
                                              X.loc[X[name].notna(), name])
        fits.clear()
        with patch("estatecnica.tabular.missing_outcome.fit_ols_summary",
                   side_effect=capture_fit):
            observed_only = pool_missing_outcome_ols(
                X, y, analysis="observed_only", auxiliary=auxiliary,
                n_imputations=4, max_iter=4, random_state=9)
        self.assertEqual(observed_only.n_analyzed, int(y.notna().sum()))
        self.assertTrue(all(outcome.index.equals(y.dropna().index)
                            for _, outcome in fits))
        repeated = pool_missing_outcome_ols(
            X, y, analysis="include_imputed", auxiliary=auxiliary,
            n_imputations=4, max_iter=4, random_state=9)
        pd.testing.assert_frame_equal(included.coefficients, repeated.coefficients)

    def test_observed_only_without_missing_predictors_matches_complete_case(self):
        X, y, _ = self._sample_data()
        X = X.fillna(X.mean())
        pooled = pool_missing_outcome_ols(
            X, y, analysis="observed_only", n_imputations=3,
            max_iter=3, random_state=4)
        complete_case = fit_ols_summary(X.loc[y.notna()], y.dropna(),
                                        compute_vif=False)
        np.testing.assert_allclose(pooled.coefficients["estimate"],
                                   complete_case.coefficients["estimate"])
        np.testing.assert_allclose(pooled.coefficients["between_variance"], 0,
                                   atol=1e-20)

    def test_rejects_invalid_policy_inputs(self):
        X, y, auxiliary = self._sample_data()
        for predictors, outcome, kwargs, message in [
                (X, y, {"analysis": "auto"}, "analysis"),
                (X, y.fillna(0), {"analysis": "include_imputed"}, "missing outcome"),
                (X, y, {"analysis": "observed_only", "auxiliary": auxiliary.iloc[::-1]},
                 "auxiliary"),
                (X, y, {"analysis": "observed_only",
                        "auxiliary": auxiliary.assign(
                            surrogate=auxiliary.surrogate.mask(auxiliary.index == 0))},
                 "auxiliary"),
                (X.assign(z=np.nan), y, {"analysis": "observed_only"}, "all-missing"),
                (X, y, {"analysis": "observed_only", "n_imputations": 1},
                 "n_imputations")]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    pool_missing_outcome_ols(predictors, outcome, **kwargs)

    def test_outcome_sensitivity_reuses_draws_and_matches_baseline(self):
        X, y, auxiliary = self._sample_data()
        original_X, original_y = X.copy(deep=True), y.copy(deep=True)
        fits = []
        real_fit = fit_ols_summary

        def capture_fit(predictors, outcome, **kwargs):
            fits.append((predictors.copy(deep=True), outcome.copy(deep=True)))
            return real_fit(predictors, outcome, **kwargs)

        with patch("estatecnica.tabular.missing_outcome.fit_ols_summary",
                   side_effect=capture_fit):
            result = sensitivity_missing_outcome_ols(
                X, y, [-1, 1], auxiliary=auxiliary,
                n_imputations=4, max_iter=3, random_state=8)
        self.assertTrue(X.equals(original_X))
        self.assertTrue(y.equals(original_y))
        self.assertEqual(result.deltas, (-1.0, 0.0, 1.0))
        self.assertEqual(result.n_missing_outcome, 30)
        self.assertEqual(len(result.per_imputation), 4 * 3 * 3)
        for offset in range(0, len(fits), 3):
            low_X, low_y = fits[offset]
            baseline_X, baseline_y = fits[offset + 1]
            high_X, high_y = fits[offset + 2]
            pd.testing.assert_frame_equal(low_X, baseline_X)
            pd.testing.assert_frame_equal(high_X, baseline_X)
            np.testing.assert_allclose(low_y.loc[y.isna()],
                                       baseline_y.loc[y.isna()] - 1)
            np.testing.assert_allclose(high_y.loc[y.isna()],
                                       baseline_y.loc[y.isna()] + 1)
            np.testing.assert_array_equal(low_y.loc[y.notna()], y.dropna())
        baseline = pool_missing_outcome_ols(
            X, y, analysis="include_imputed", auxiliary=auxiliary,
            n_imputations=4, max_iter=3, random_state=8)
        at_zero = result.coefficients.loc[result.coefficients.delta == 0].set_index("term")
        pd.testing.assert_frame_equal(at_zero[baseline.coefficients.columns],
                                      baseline.coefficients, check_names=False)
        ax = plot_outcome_sensitivity(result, "x", show=False)
        self.assertTrue(ax.has_data())
        plt.close("all")

    def test_outcome_sensitivity_rejects_invalid_deltas(self):
        X, y, _ = self._sample_data()
        for deltas, message in [([0], "nonzero"), ([1, 1], "unique"),
                                ([float("nan")], "finite"), (1, "one-dimensional")]:
            with self.subTest(deltas=deltas):
                with self.assertRaisesRegex(ValueError, message):
                    sensitivity_missing_outcome_ols(X, y, deltas)


if __name__ == "__main__":
    unittest.main()
