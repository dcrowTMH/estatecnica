"""Multi-column categorical chained imputation and pooled OLS contracts."""

import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (fit_ols_summary, plot_mixed_imputation_trace,
                                 plot_pooled_ols_intervals,
                                 pool_multicategorical_imputation_ols)


class MultiCategoricalImputationTests(unittest.TestCase):
    def _sample_data(self):
        rng = np.random.default_rng(105)
        n = 220
        x = rng.normal(size=n)
        group = rng.choice(["A", "B"], size=n)
        tier = rng.choice(["low", "mid", "high"], size=n,
                          p=[0.35, 0.4, 0.25])
        y = pd.Series(2 + 1.1*x + 0.8*(group == "B")
                      + 1.0*(tier == "mid") - 0.6*(tier == "high")
                      + rng.normal(scale=1.4, size=n))
        X = pd.DataFrame({"x": x, "group": group.astype(object),
                          "tier": tier.astype(object)})
        X.loc[::7, "x"] = np.nan
        X.loc[::5, "group"] = None
        X.loc[::6, "tier"] = None
        return X, y

    def test_overlapping_missingness_preserves_observed_and_stable_terms(self):
        X, y = self._sample_data()
        original = X.copy(deep=True)
        designs = []
        real_fit = fit_ols_summary

        def capture_fit(predictors, outcome, **kwargs):
            designs.append(predictors.copy(deep=True))
            return real_fit(predictors, outcome, **kwargs)

        with patch("estatecnica.tabular.multicategorical_imputation.fit_ols_summary",
                   side_effect=capture_fit):
            result = pool_multicategorical_imputation_ols(
                X, y, ["group", "tier"], references={"group": "A", "tier": "low"},
                n_imputations=4, n_cycles=3, random_state=17)
        self.assertTrue(X.equals(original))
        self.assertEqual(result.categorical_columns, ("group", "tier"))
        self.assertEqual(result.levels["tier"], ("low", "high", "mid"))
        self.assertEqual(result.coefficients.index.tolist(),
                         ["const", "x", "group[B]", "tier[high]", "tier[mid]"])
        for name in ("group", "tier"):
            counts = result.imputed_counts.loc[result.imputed_counts.column == name]
            self.assertTrue((counts.groupby("imputation").imputed_count.sum()
                             == X[name].isna().sum()).all())
        self.assertEqual(len(result.chain_trace), 4 * 4 * (2 + 2 + 3))
        self.assertEqual(len(result.numeric_imputed_means), 4)
        final_tier_mid = result.chain_trace.loc[
            (result.chain_trace.cycle == 3) &
            (result.chain_trace.variable == "tier[mid]"),
            ["imputation", "value"]].set_index("imputation")["value"]
        tier_mid_counts = result.imputed_counts.loc[
            (result.imputed_counts.column == "tier") &
            (result.imputed_counts.level == "mid"),
            ["imputation", "imputed_count"]].set_index("imputation")["imputed_count"]
        np.testing.assert_allclose(final_tier_mid.loc[tier_mid_counts.index],
                                   tier_mid_counts / X.tier.isna().sum())
        for design in designs:
            np.testing.assert_array_equal(design.loc[X.x.notna(), "x"],
                                          X.loc[X.x.notna(), "x"])
            np.testing.assert_array_equal(
                design.loc[X.group.notna(), "group[B]"],
                (X.loc[X.group.notna(), "group"] == "B").astype(float))
            for level in ("high", "mid"):
                np.testing.assert_array_equal(
                    design.loc[X.tier.notna(), f"tier[{level}]"],
                    (X.loc[X.tier.notna(), "tier"] == level).astype(float))
        repeated = pool_multicategorical_imputation_ols(
            X, y, ["group", "tier"], references={"group": "A", "tier": "low"},
            n_imputations=4, n_cycles=3, random_state=17)
        pd.testing.assert_frame_equal(result.coefficients, repeated.coefficients)
        pd.testing.assert_frame_equal(result.chain_trace, repeated.chain_trace)
        self.assertAlmostEqual(result.coefficients.loc["x", "estimate"], 1.1,
                               delta=0.4)
        self.assertTrue(plot_mixed_imputation_trace(
            result, "tier[mid]", statistic="proportion", show=False).has_data())
        self.assertTrue(plot_pooled_ols_intervals(result, show=False).has_data())
        plt.close("all")

    def test_accepts_only_categorical_predictors_and_validates_inputs(self):
        X, y = self._sample_data()
        categories = X[["group", "tier"]]
        pooled = pool_multicategorical_imputation_ols(
            categories, y, ["group", "tier"], n_imputations=3, n_cycles=2)
        self.assertEqual(pooled.numeric_imputed_means.columns.tolist(),
                         ["imputation", "column", "imputed_mean"])
        self.assertTrue(pooled.numeric_imputed_means.empty)
        for predictors, outcome, columns, kwargs, message in [
                (X, y, ["group"], {}, "at least two"),
                (X, y, ["group", "group"], {}, "distinct"),
                (X, y, [["group"], "tier"], {}, "distinct"),
                (X, y, ["group", "tier"], {"references": {"tier": "none"}},
                 "reference"),
                (X.assign(tier=X.tier.fillna("low")), y, ["group", "tier"], {},
                 "missing values"),
                (X, y.mask(y.index == 0), ["group", "tier"], {}, "complete"),
                (X, y, ["group", "tier"], {"n_cycles": 1}, "n_cycles")]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    pool_multicategorical_imputation_ols(
                        predictors, outcome, columns, **kwargs)


if __name__ == "__main__":
    unittest.main()
