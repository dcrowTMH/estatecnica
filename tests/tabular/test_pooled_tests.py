"""D1 pooled joint Wald tests for OLS after multiple imputation."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import f

from estatecnica.tabular import (PooledOlsResult,
                                 pool_categorical_imputation_ols,
                                 pool_multicategorical_imputation_ols,
                                 pooled_ols_wald_test,
                                 test_pooled_categorical_factor)


class PooledWaldTests(unittest.TestCase):
    def _synthetic_result(self, estimates):
        covariance = pd.DataFrame([[0.25, 0.05], [0.05, 0.36]],
                                  index=["a", "b"], columns=["a", "b"])
        rows = [{"imputation": number, "term": term, "estimate": value}
                for number, pair in enumerate(estimates, start=1)
                for term, value in zip(("a", "b"), pair)]
        return PooledOlsResult(
            coefficients=pd.DataFrame(index=["a", "b"]),
            per_imputation=pd.DataFrame(rows), n_imputations=len(estimates),
            n_observations=100, missing_counts=pd.Series(dtype=int),
            per_imputation_covariance=tuple(covariance.copy()
                                            for _ in estimates))

    def test_d1_matches_matrix_calculation_and_small_m_branch(self):
        estimates = np.array([[1.0, 0.2], [1.2, 0.3], [0.9, 0.1],
                              [1.1, 0.4], [1.0, 0.2]])
        result = pooled_ols_wald_test(self._synthetic_result(estimates), ["a", "b"])
        within = np.array([[0.25, 0.05], [0.05, 0.36]])
        between = np.cov(estimates, rowvar=False, ddof=1)
        r = (1 + 1/5) * np.trace(np.linalg.solve(within, between)) / 2
        expected_f = estimates.mean(axis=0) @ np.linalg.solve(
            (1 + r) * within, estimates.mean(axis=0)) / 2
        t = 2 * (5 - 1)
        expected_df = 4 + (t - 4) * (1 + (1 - 2/t)/r)**2
        self.assertAlmostEqual(result.relative_increase_variance, r)
        self.assertAlmostEqual(result.f_statistic, expected_f)
        self.assertAlmostEqual(result.df_denom, expected_df)
        self.assertAlmostEqual(result.p_value, f.sf(expected_f, 2, expected_df))
        small = pooled_ols_wald_test(self._synthetic_result(estimates[:2]), ["a", "b"])
        self.assertEqual(small.df_num, 2)
        self.assertTrue(np.isfinite(small.df_denom))

    def test_zero_between_variance_and_invalid_terms(self):
        pooled = self._synthetic_result(np.tile([0.3, -0.2], (3, 1)))
        result = pooled_ols_wald_test(pooled, ["a", "b"])
        self.assertEqual(result.relative_increase_variance, 0)
        self.assertTrue(np.isinf(result.df_denom))
        for terms in ([], ["a", "a"], ["unknown"], "a"):
            with self.subTest(terms=terms):
                with self.assertRaisesRegex(ValueError, "terms"):
                    pooled_ols_wald_test(pooled, terms)

    def test_categorical_factor_uses_all_nonreference_terms(self):
        rng = np.random.default_rng(125)
        n = 220
        x = rng.normal(size=n)
        group = rng.choice(["A", "B", "C"], size=n)
        tier = rng.choice(["low", "high"], size=n)
        y = pd.Series(2 + 0.8*x + 2*(group == "B") - 1.3*(group == "C")
                      + 0.5*(tier == "high") + rng.normal(scale=1, size=n))
        X = pd.DataFrame({"x": x, "group": group.astype(object),
                          "tier": tier.astype(object)})
        X.loc[::5, "group"] = None
        single = pool_categorical_imputation_ols(
            X[["x", "group"]], y, "group", reference="A",
            n_imputations=5, random_state=13)
        factor = test_pooled_categorical_factor(single, "group")
        self.assertEqual(factor.terms, ("group[B]", "group[C]"))
        self.assertEqual(factor.df_num, 2)
        self.assertLess(factor.p_value, 0.05)
        self.assertEqual(len(single.per_imputation_covariance), 5)
        for covariance in single.per_imputation_covariance:
            self.assertEqual(covariance.index.tolist(),
                             single.coefficients.index.tolist())
        X.loc[::6, "tier"] = None
        multi = pool_multicategorical_imputation_ols(
            X, y, ["group", "tier"], references={"group": "A", "tier": "low"},
            n_imputations=4, n_cycles=3, random_state=13)
        self.assertEqual(test_pooled_categorical_factor(multi, "tier").terms,
                         ("tier[high]",))
        with self.assertRaisesRegex(ValueError, "column"):
            test_pooled_categorical_factor(multi, "x")


if __name__ == "__main__":
    unittest.main()
