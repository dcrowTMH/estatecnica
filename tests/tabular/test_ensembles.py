"""Tree and ensemble builders for tabular prediction."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from estatecnica.tabular import (
    compare_classifiers_on_validation, compare_regressors_on_validation,
    make_decision_tree_classifier, make_decision_tree_regressor,
    make_hist_gbdt_classifier, make_hist_gbdt_regressor,
    make_linear_regression, make_random_forest_classifier,
    make_random_forest_regressor, plot_tree_depth_scores,
    split_classification_data, split_regression_data, tree_depth_scores,
)


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        x = rng.uniform(-3, 3, 180)
        z = rng.normal(size=180)
        self.X = pd.DataFrame({"x": x, "z": z})
        self.regression_y = pd.Series(2*x*x + rng.normal(scale=0.4, size=180))
        self.classification_y = pd.Series(np.where(np.abs(x) > 1.4, "outer", "inner"))

    def test_nonlinear_regressors_and_oob(self):
        parts = split_regression_data(self.X, self.regression_y, validation_size=0.2)
        models = {
            "linear": make_linear_regression(),
            "tree": make_decision_tree_regressor(max_depth=4),
            "forest": make_random_forest_regressor(n_estimators=60),
            "boosting": make_hist_gbdt_regressor(max_iter=80, min_samples_leaf=5),
        }
        scores = compare_regressors_on_validation(
            models, parts.X_train, parts.y_train,
            parts.X_validation, parts.y_validation).set_index("model")
        self.assertTrue((scores.status == "ok").all())
        self.assertLess(scores.loc["boosting", "rmse"], scores.loc["linear", "rmse"])
        forest = clone(models["forest"]).fit(parts.X_train, parts.y_train)
        self.assertTrue(np.isfinite(forest.named_steps["model"].oob_score_))
        self.assertEqual(len(forest.steps), 1)

    def test_classifiers_and_native_nan_boosting(self):
        parts = split_classification_data(self.X, self.classification_y,
                                          validation_size=0.2)
        models = {
            "tree": make_decision_tree_classifier(max_depth=4),
            "forest": make_random_forest_classifier(n_estimators=60),
            "boosting": make_hist_gbdt_classifier(max_iter=80, min_samples_leaf=5),
        }
        scores = compare_classifiers_on_validation(
            models, parts.X_train, parts.y_train,
            parts.X_validation, parts.y_validation)
        self.assertTrue((scores.status == "ok").all())
        self.assertGreater(scores.balanced_accuracy.min(), 0.75)
        missing = self.X.copy()
        missing.loc[missing.index[::9], "x"] = np.nan
        for model, target in ((make_hist_gbdt_regressor(max_iter=40, min_samples_leaf=5), self.regression_y),
                              (make_hist_gbdt_classifier(max_iter=40, min_samples_leaf=5), self.classification_y)):
            fitted = model.fit(missing.iloc[:120], target.iloc[:120])
            self.assertEqual(len(fitted.predict(missing.iloc[120:])), 60)

    def test_depth_scores_and_plot(self):
        regression = tree_depth_scores(self.X, self.regression_y, [1, 2, 4], cv=3)
        classification = tree_depth_scores(self.X, self.classification_y,
                                           [1, 2, 4], task="classification", cv=3)
        self.assertEqual(regression.score_name.unique().tolist(), ["rmse"])
        self.assertEqual(classification.score_name.unique().tolist(), ["balanced_accuracy"])
        self.assertLess(regression.loc[regression.max_depth == 4, "validation_mean"].iloc[0],
                        regression.loc[regression.max_depth == 1, "validation_mean"].iloc[0])
        self.assertIsNotNone(plot_tree_depth_scores(regression, show=False))
        plt.close("all")
        with self.assertRaisesRegex(ValueError, "distinct"):
            tree_depth_scores(self.X, self.regression_y, [1, 1])
        with self.assertRaisesRegex(ValueError, "max_depth"):
            make_decision_tree_regressor(max_depth=0)
        with self.assertRaisesRegex(ValueError, "ccp_alpha"):
            make_decision_tree_classifier(ccp_alpha="invalid")
        with self.assertRaisesRegex(ValueError, "depths"):
            tree_depth_scores(self.X, self.regression_y, None)


if __name__ == "__main__":
    unittest.main()
