import unittest

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from estatecnica.tabular import grouped_permutation_importance, nested_selection_scores


class FeatureSelectionTests(unittest.TestCase):
    def test_grouped_permutation_recovers_duplicate_signal(self):
        values = np.linspace(-1, 1, 80)
        X = pd.DataFrame({"metres": values, "feet": values * 3.28084,
                          "noise": np.random.default_rng(2).normal(size=80)})
        y = values * 2
        model = LinearRegression().fit(X.iloc[:50], y[:50])
        single = grouped_permutation_importance(model, X.iloc[50:], y[50:],
                                                 n_repeats=20, random_state=1)
        grouped = grouped_permutation_importance(
            model, X.iloc[50:], y[50:],
            feature_groups={"size": ("metres", "feet")},
            n_repeats=20, random_state=1,
        )
        self.assertTrue(single.set_index("group").loc["metres", "correlated_outside_group"])
        self.assertFalse(grouped.set_index("group").loc["size", "correlated_outside_group"])
        self.assertGreater(grouped.set_index("group").loc["size", "importance_mean"],
                           single.set_index("group").loc["metres", "importance_mean"])

    def test_nested_selection_returns_only_outer_scores(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(60, 4))
        y = X[:, 0] * 2 + rng.normal(scale=0.5, size=60)
        model = Pipeline([("scale", StandardScaler()),
                          ("select", SelectKBest(f_regression)),
                          ("model", LinearRegression())])
        result = nested_selection_scores(model, {"select__k": [1, 2]}, X, y,
                                         inner_cv=3, outer_cv=3, scoring="neg_mean_absolute_error")
        self.assertEqual(len(result), 3)
        self.assertTrue(np.isfinite(result.outer_score).all())
        self.assertTrue(all("select__k" in params for params in result.best_params))


if __name__ == "__main__":
    unittest.main()
