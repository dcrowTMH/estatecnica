"""Reference cases and boundary behavior for public inference helpers."""

import unittest
import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep

from estatecnica.categorical import (
    chi_square_independence_test, fisher_exact_test, one_sample_proportion_test,
    simulate_chi_square_independence, simulate_two_sample_proportion_test,
    two_sample_proportion_test,
)
from estatecnica.tabular import (
    bootstrap_ci, mann_whitney_test, oneway_anova_test,
    posthoc_pairwise_test, simulate_two_sample_ztest,
    wilcoxon_signed_rank_test, correlation_test,
)


class NumericInferenceDetails(unittest.TestCase):
    def test_independent_rank_effect_and_seeded_interval(self):
        result = mann_whitney_test([1, 2], [3, 4], n_bootstrap=100, seed=9)
        self.assertEqual(result.effect_size, 0)
        self.assertEqual(result.details["cliffs_delta"], -1)
        self.assertEqual(result.details["hodges_lehmann_shift"], -2)
        self.assertEqual(result.ci_estimand, "probability_superiority")
        self.assertEqual(result.ci_lower, 0)
        self.assertEqual(result.ci_upper, 0)
        self.assertEqual(result, mann_whitney_test([1, 2], [3, 4], n_bootstrap=100, seed=9))
        self.assertEqual(mann_whitney_test([1, 2], [3, 4], alternative="greater",
                                           n_bootstrap=100).ci_upper, 1)

    def test_paired_pseudomedian_and_rank_biserial(self):
        result = wilcoxon_signed_rank_test([1, 2, 3, 4], n_bootstrap=100, seed=9)
        self.assertAlmostEqual(result.effect_size, 2.5)
        self.assertAlmostEqual(result.details["rank_biserial_nonzero"], 1)
        self.assertEqual(result.ci_estimand, "hodges_lehmann_pseudomedian")
        with self.assertRaisesRegex(ValueError, "nonzero difference"):
            wilcoxon_signed_rank_test([0, 0, 0])
        correlation = correlation_test([1, 2, 3, 4, 5], [1, 3, 2, 5, 4],
                                       method="spearman", alternative="greater",
                                       n_bootstrap=100, seed=3)
        self.assertEqual(correlation.ci_upper, 1)

    def test_anova_effect_and_games_howell_adjustment(self):
        groups = ([1, 2, 3, 4], [2, 3, 4, 5], [5, 6, 7, 8])
        result = oneway_anova_test(*groups, equal_var=True)
        self.assertGreater(result.details["omega_squared"], 0)
        self.assertLess(result.details["omega_squared"], result.effect_size)
        pairs = posthoc_pairwise_test(groups, method="games_howell").comparisons
        np.testing.assert_allclose(pairs.pvalue, pairs.pvalue_adjusted)

    def test_bootstrap_degenerate_and_known_variance_simulation(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(ValueError, "undefined"):
                bootstrap_ci([1, 1, 1, 1], n_resamples=100)
        first = simulate_two_sample_ztest(n_simulations=20, seed=5)
        self.assertTrue(first.equals(simulate_two_sample_ztest(n_simulations=20, seed=5)))


class CategoricalInferenceDetails(unittest.TestCase):
    def test_exact_and_z_proportions_with_named_intervals(self):
        exact = one_sample_proportion_test(6, 10, p0=0.5, alternative="greater")
        self.assertAlmostEqual(exact.pvalue, stats.binomtest(6, 10, 0.5,
                                                              alternative="greater").pvalue)
        self.assertEqual(exact.ci_upper, 1)
        self.assertEqual(exact.ci_method, "wilson_score")
        ztest = one_sample_proportion_test(6, 10, p0=0.5, method="ztest")
        self.assertEqual(ztest.test_name, "one_proportion_z")
        result = two_sample_proportion_test(6, 10, 3, 10)
        lower, upper = confint_proportions_2indep(6, 10, 3, 10,
                                                   method="newcomb", compare="diff")
        self.assertAlmostEqual(result.ci_lower, lower)
        self.assertAlmostEqual(result.ci_upper, upper)
        self.assertEqual(result.ci_estimand, "proportion_difference")
        self.assertEqual(fisher_exact_test([[8, 2], [3, 7]],
                                           alternative="greater").ci_upper, float("inf"))

    def test_invalid_pooled_variance_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "pooled variation"):
            two_sample_proportion_test(0, 10, 0, 10)
        result = simulate_two_sample_proportion_test(
            n_a=5, n_b=5, true_p_a=0, true_p_b=0, n_simulations=12, seed=3)
        self.assertFalse(result["Valid Test"].any())
        self.assertTrue(result["P-Value"].isna().all())

    def test_sparse_warning_and_null_simulation(self):
        sparse = chi_square_independence_test([[2, 1], [1, 2]])
        self.assertTrue(sparse.test.warnings)
        trials = simulate_chi_square_independence(n_samples=120,
                                                  n_simulations=1000, seed=17)
        valid = trials.loc[trials["Valid Test"], "Reject Null"]
        self.assertEqual(len(valid), 1000)
        self.assertTrue(0.02 < valid.mean() < 0.08)


if __name__ == "__main__":
    unittest.main()
