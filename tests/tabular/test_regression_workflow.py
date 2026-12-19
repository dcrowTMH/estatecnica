import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold

from estatecnica.tabular import (
    compare_regressors, compare_regressors_on_validation,
    cross_validate_regressor, fit_ols_summary, make_linear_regression,
    ols_assumption_tests, ols_influence_diagnostics,
    plot_coefficient_intervals, plot_predicted_vs_actual,
    plot_regression_diagnostics, regression_metrics, split_regression_data,
)


class RegressionWorkflowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=80)
        z = rng.normal(size=80)
        self.X = pd.DataFrame({"x": x, "z": z}, index=pd.RangeIndex(100, 180))
        self.y = pd.Series(2 + 3*x - z + rng.normal(scale=0.3+0.2*np.abs(x), size=80),
                           index=self.X.index)

    def test_ols_covariance_and_vif(self):
        ordinary = fit_ols_summary(self.X, self.y)
        robust = fit_ols_summary(self.X, self.y, cov_type="HC3")
        self.assertEqual(ordinary.cov_type, "nonrobust")
        self.assertNotAlmostEqual(ordinary.coefficients.loc["x", "std_error"],
                                  robust.coefficients.loc["x", "std_error"])
        self.assertTrue(np.isfinite(robust.coefficients.loc["x", "vif"]))
        self.assertAlmostEqual(robust.coefficients.loc["x", "estimate"], 3, delta=0.2)
        collinear = self.X.assign(near_x=self.X.x + 0.001*np.sin(np.arange(len(self.X))))
        self.assertGreater(fit_ols_summary(collinear, self.y).coefficients.loc["x", "vif"], 100)
        hac = fit_ols_summary(self.X, self.y, cov_type="HAC", cov_kwds={"maxlags": 2})
        self.assertEqual(hac.cov_type, "HAC")
        with self.assertRaisesRegex(ValueError, "maxlags"):
            fit_ols_summary(self.X, self.y, cov_type="HAC")
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            fit_ols_summary(self.X.assign(copy=self.X.x), self.y)

    def test_influence_assumptions_and_metrics(self):
        X = self.X.copy()
        y = self.y.copy()
        X.loc[179, "x"] = 15
        y.loc[179] = -20
        influence = ols_influence_diagnostics(X, y)
        self.assertTrue(influence.loc[179, "influential_flag"])
        self.assertTrue(influence.loc[179, "high_leverage_flag"])
        self.assertIn("breusch_pagan_p_value", ols_assumption_tests(X, y))
        scores = regression_metrics([0, 1, 2], [0, 2, 2], n_features=1)
        self.assertIn("adjusted_r_squared", scores)
        self.assertAlmostEqual(scores["max_error"], 1)
        self.assertAlmostEqual(scores["smape"], 2/9)

    def test_split_cv_and_validation(self):
        split = split_regression_data(self.X, self.y, validation_size=0.2)
        self.assertEqual((len(split.X_train), len(split.X_validation), len(split.X_test)),
                         (48, 16, 16))
        self.assertEqual(len(set(split.X_train.index) & set(split.X_test.index)), 0)
        model = make_linear_regression()
        self.assertEqual(model.named_steps["scale"].__class__.__name__, "StandardScaler")
        folds = cross_validate_regressor(model, split.X_train, split.y_train, cv=4)
        self.assertEqual(len(folds), 4)
        self.assertTrue((folds.rmse > 0).all())
        groups = np.repeat(np.arange(8), 6)
        grouped = cross_validate_regressor(model, split.X_train, split.y_train,
                                           cv=GroupKFold(4), groups=groups)
        self.assertEqual(len(grouped), 4)
        with self.assertRaisesRegex(ValueError, "group-aware"):
            cross_validate_regressor(model, split.X_train, split.y_train, groups=groups)
        models = {"linear": model, "baseline": DummyRegressor()}
        validation = compare_regressors_on_validation(
            models, split.X_train, split.y_train, split.X_validation, split.y_validation)
        self.assertLess(validation.set_index("model").loc["linear", "rmse"],
                        validation.set_index("model").loc["baseline", "rmse"])
        cv = compare_regressors(models, split.X_train, split.y_train, cv=4)
        self.assertTrue((cv.status == "ok").all())

    def test_plots(self):
        summary = fit_ols_summary(self.X, self.y)
        influence = ols_influence_diagnostics(self.X, self.y)
        self.assertIsNotNone(plot_coefficient_intervals(summary, show=False))
        self.assertIsNotNone(plot_predicted_vs_actual(self.y, summary.fitted, show=False))
        axes = plot_regression_diagnostics(
            summary.fitted, summary.residuals, influence.leverage,
            influence.cooks_distance, show=False)
        self.assertEqual(axes.shape, (2, 2))
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
