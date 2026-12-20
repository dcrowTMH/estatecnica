"""Regularized regression builders and train-only penalty paths."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (
    compare_regressors_on_validation, make_elasticnet_regressor,
    make_lasso_regressor, make_linear_regression, make_ridge_regressor,
    plot_regularization_path, regularization_path_scores,
    split_regression_data,
)


class RegularizedRegressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=120)
        self.X = pd.DataFrame({
            "signal": x,
            "correlated": x + rng.normal(scale=0.06, size=120),
            "noise_a": rng.normal(size=120),
            "noise_b": rng.normal(size=120),
        })
        self.y = pd.Series(2 + 3*x + rng.normal(scale=0.35, size=120))

    def test_builders_fit_scaler_only_on_supplied_rows(self):
        for builder in (make_ridge_regressor, make_lasso_regressor,
                        make_elasticnet_regressor):
            model = builder(alpha=0.1).fit(self.X.iloc[:80], self.y.iloc[:80])
            np.testing.assert_allclose(model.named_steps["scale"].mean_,
                                       self.X.iloc[:80].mean().to_numpy())
            self.assertEqual(len(model.predict(self.X.iloc[80:])), 40)
        with self.assertRaisesRegex(ValueError, "alpha"):
            make_lasso_regressor(alpha=0)
        with self.assertRaisesRegex(ValueError, "l1_ratio"):
            make_elasticnet_regressor(l1_ratio=0)

    def test_path_cv_and_one_se_rule(self):
        split = split_regression_data(self.X, self.y, validation_size=0.2)
        alphas = [0.001, 0.01, 0.1, 1, 10]
        for kind in ("ridge", "lasso", "elasticnet"):
            path = regularization_path_scores(split.X_train, split.y_train,
                                              model=kind, alphas=alphas, cv=3)
            self.assertEqual(path.scores.alpha.tolist(), alphas)
            self.assertGreaterEqual(path.alpha_1se, path.best_alpha)
            self.assertTrue((path.scores.validation_mean >= 0).all())
            self.assertEqual(path.coefficients.columns.tolist(),
                             ["alpha"] + self.X.columns.tolist())
            self.assertTrue(np.isfinite(path.scores.validation_se).all())
        self.assertLess(path.scores.iloc[-1].n_nonzero,
                        path.scores.iloc[0].n_nonzero)

    def test_compare_on_held_out_validation_and_plot(self):
        split = split_regression_data(self.X, self.y, validation_size=0.2)
        path = regularization_path_scores(split.X_train, split.y_train,
                                          model="lasso", alphas=[0.01, 0.1, 1, 10], cv=3)
        models = {"ols": make_linear_regression(),
                  "ridge": make_ridge_regressor(0.1),
                  "lasso": make_lasso_regressor(path.alpha_1se)}
        scores = compare_regressors_on_validation(
            models, split.X_train, split.y_train,
            split.X_validation, split.y_validation)
        self.assertTrue((scores.status == "ok").all())
        self.assertTrue((scores.rmse > 0).all())
        axes = plot_regularization_path(path, show=False)
        self.assertEqual(axes.shape, (2,))
        plt.close("all")

    def test_reject_invalid_numeric_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            regularization_path_scores(self.X.assign(signal=np.nan), self.y,
                                       alphas=[0.1, 1], cv=3)
        with self.assertRaisesRegex(ValueError, "distinct"):
            regularization_path_scores(self.X, self.y, alphas=[1, 1], cv=3)
        with self.assertRaisesRegex(ValueError, "indices"):
            regularization_path_scores(self.X, self.y.sample(frac=1, random_state=2),
                                       alphas=[0.1, 1], cv=3)


if __name__ == "__main__":
    unittest.main()
