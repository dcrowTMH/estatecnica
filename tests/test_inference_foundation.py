import unittest

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from estatecnica.core import StatTestResult, validate_alpha, validate_paired_1d
from estatecnica.tabular import (bootstrap_ci, brunner_munzel_test, compare_two_groups,
                                 correlation_matrix_with_pvalues, correlation_test,
                                 ecdf_with_bands, friedman_test,
                                 kde_density, kruskal_wallis_test,
                                 ks_two_sample_test, lowess_smooth,
                                 mann_whitney_test, normality_test, one_sample_ttest,
                                 one_sample_ztest, oneway_anova_test,
                                 paired_ttest, permutation_two_sample_test, posthoc_pairwise_test,
                                 plot_bootstrap_distribution, plot_ecdf_bands,
                                 plot_group_comparison, plot_lowess_fit,
                                 sign_test, two_sample_ttest, two_sample_ztest,
                                 simulate_one_sample_ztest, simulate_two_sample_ttest,
                                 variance_homogeneity_test,
                                 wilcoxon_signed_rank_test)
from estatecnica.categorical import (chi_square_goodness_of_fit,
                                     chi_square_independence_test, cochrans_q_test,
                                     collapse_rare_categories, contingency_table,
                                     fisher_exact_test, mcnemar_test,
                                     odds_ratio_and_risk_ratio,
                                     one_sample_proportion_test, proportion_table,
                                     plot_contingency_residuals, plot_proportion_intervals,
                                     simulate_chi_square_gof,
                                     simulate_chi_square_independence,
                                     simulate_proportion_test,
                                     two_sample_proportion_test)


class InferenceFoundationTests(unittest.TestCase):
    def test_numeric_results_and_alignment(self):
        x, y = [2., 3., 4., 5., 6.], [1., 2., 3., 4., 6.]
        result = two_sample_ttest(x, y)
        self.assertIsInstance(result, StatTestResult)
        self.assertEqual(result.test_name, "welch_t")
        self.assertAlmostEqual(result.statistic, stats.ttest_ind(x, y, equal_var=False).statistic)
        self.assertLess(result.ci_lower, result.ci_upper)
        self.assertEqual(one_sample_ttest(x).effect_size_name, "cohen_d")
        self.assertEqual(paired_ttest(x, y).sample_sizes, (5,))
        self.assertEqual(mann_whitney_test(x, y).effect_size_name, "probability_superiority")
        with self.assertRaisesRegex(ValueError, "matching indices"):
            validate_paired_1d(pd.Series(x, index=range(5)),
                               pd.Series(y, index=range(1, 6)))

    def test_group_resampling_and_dkw(self):
        groups = ([1, 2, 3, 4], [2, 3, 4, 5], [4, 5, 6, 7])
        self.assertEqual(kruskal_wallis_test(*groups).sample_sizes, (4, 4, 4))
        self.assertEqual(friedman_test(*groups).effect_size_name, "kendall_w")
        self.assertEqual(variance_homogeneity_test(*groups).details["center"], "median")
        self.assertAlmostEqual(correlation_test(groups[0], groups[1]).effect_size, 1)
        interval = bootstrap_ci(groups[0], n_resamples=200, seed=2)
        self.assertLess(interval.ci_lower, interval.ci_upper)
        bands = ecdf_with_bands(groups[0])
        self.assertTrue((bands.dkw_lower <= bands.ecdf).all())
        self.assertTrue((bands.ecdf <= bands.dkw_upper).all())

    def test_categorical_transforms_and_tests(self):
        table = contingency_table(["A", "A", "B", "B"], ["X", "Y", "X", "X"])
        self.assertEqual(table.to_numpy().sum(), 4)
        self.assertAlmostEqual(proportion_table(table).iloc[0].sum(), 1)
        self.assertEqual(collapse_rare_categories(["a", "a", "b"], min_count=2).iloc[-1], "Other")
        prop = one_sample_proportion_test(6, 10)
        self.assertEqual(prop.effect_size_name, "proportion")
        diff = two_sample_proportion_test(6, 10, 3, 10)
        self.assertAlmostEqual(diff.effect_size, 0.3)
        chi = chi_square_independence_test([[20, 10], [10, 20]])
        self.assertEqual(chi.expected.shape, (2, 2))
        self.assertGreater(chi.cramers_v, 0)
        self.assertEqual(fisher_exact_test([[8, 2], [3, 7]]).effect_size_name, "odds_ratio")
        self.assertEqual(mcnemar_test([[8, 2], [6, 4]]).details["discordant_pairs"], 8)
        self.assertEqual(chi_square_goodness_of_fit([15, 10, 5]).sample_sizes, (30,))
        matrix = [[0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 1, 0]]
        self.assertEqual(cochrans_q_test(matrix).sample_sizes, (4, 3))
        ratios = odds_ratio_and_risk_ratio([[8, 2], [3, 7]])
        self.assertGreater(ratios["odds_ratio"], 1)

    def test_additional_numeric_primitives(self):
        x = [1., 2., 3., 4., 5., 6.]
        y = [2., 3., 4., 5., 6., 7.]
        self.assertEqual(one_sample_ztest(x, pop_std=2).test_name, "one_sample_z")
        self.assertEqual(sign_test(x).effect_size_name, "positive_fraction")
        self.assertEqual(wilcoxon_signed_rank_test(x).test_name, "wilcoxon_signed_rank")
        self.assertEqual(ks_two_sample_test(x, y).test_name, "ks_two_sample")
        self.assertEqual(brunner_munzel_test(x, y).test_name, "brunner_munzel")
        self.assertEqual(oneway_anova_test(x, y, [3., 4., 5., 6., 7., 8.]).test_name,
                         "welch_anova")
        self.assertEqual(permutation_two_sample_test(x, y, n_resamples=100).test_name,
                         "permutation_two_sample")
        self.assertEqual(len(kde_density(x, grid_points=12)), 12)
        self.assertEqual(len(lowess_smooth(x, y)), len(x))
        self.assertEqual(normality_test(x).test_name, "shapiro")
        self.assertEqual(normality_test(x, method="anderson").test_name, "anderson")
        self.assertLessEqual(correlation_test(x, y, method="spearman",
                                               n_bootstrap=100).ci_upper, 1)
        self.assertEqual(two_sample_ztest(x, y, std_x=2, std_y=2).test_name,
                         "two_sample_z")
        correlation, raw, adjusted = correlation_matrix_with_pvalues(
            pd.DataFrame({"x": x, "y": y, "z": [2, 1, 4, 3, 6, 5]}))
        self.assertEqual(correlation.shape, (3, 3))
        self.assertGreaterEqual(adjusted.loc["x", "z"], raw.loc["x", "z"])
        self.assertEqual(compare_two_groups(x, y)["parametric"].test_name, "welch_t")
        self.assertEqual(compare_two_groups(x, [0., 0., 0., 0., 0., 0.], paired=True)[
            "normality_difference"].test_name, "shapiro")
        self.assertEqual(one_sample_ztest(x, pop_std=2, alternative="greater").ci_upper,
                         float("inf"))

    def test_posthoc_and_boundary_inputs(self):
        groups = ([1., 2., 3., 4.], [2., 3., 4., 5.], [7., 8., 9., 10.])
        for method in ("tukey", "games_howell", "dunn", "wilcoxon"):
            result = posthoc_pairwise_test(groups, method=method)
            self.assertEqual(len(result.comparisons), 3)
            self.assertTrue(result.comparisons.pvalue_adjusted.between(0, 1).all())
        table = [[20, 10], [10, 20]]
        chi = chi_square_independence_test(table, correction=False)
        self.assertAlmostEqual(chi.standardized_residuals.iloc[0, 0], 2.581988897471611)
        self.assertEqual(collapse_rare_categories(
            pd.Series(pd.Categorical(["a", "a", "b"])), min_count=2).iloc[-1], "Other")
        with self.assertRaises(ValueError):
            validate_alpha("0.05")
        with self.assertRaises(ValueError):
            proportion_table(pd.DataFrame([[0, 0]]), normalize="all")
        with self.assertRaises(ValueError):
            chi_square_independence_test([[0, 0], [2, 3]])

    def test_inference_plots_do_not_require_display(self):
        values = [1., 2., 3., 4., 5.]
        interval = bootstrap_ci(values, n_resamples=100, seed=1)
        chi = chi_square_independence_test([[20, 10], [10, 20]])
        plots = (
            plot_bootstrap_distribution(interval, show=False),
            plot_ecdf_bands(values, show=False),
            plot_group_comparison([values, [2., 3., 4., 5., 6.]], show=False),
            plot_lowess_fit(values, [2., 3., 3., 5., 6.], show=False),
            plot_contingency_residuals(chi, show=False),
            plot_proportion_intervals([one_sample_proportion_test(6, 10)], show=False),
        )
        self.assertTrue(all(axis.has_data() for axis in plots))
        plt.close("all")

    def test_seeded_simulations(self):
        first = simulate_one_sample_ztest(n_simulations=20, seed=8)
        self.assertTrue(first.equals(simulate_one_sample_ztest(n_simulations=20, seed=8)))
        self.assertEqual(len(simulate_two_sample_ttest(n_simulations=20, seed=8)), 20)
        self.assertEqual(len(simulate_proportion_test(n_simulations=20, seed=8)), 20)
        self.assertEqual(len(simulate_chi_square_gof(n_simulations=20, seed=8)), 20)
        independence = simulate_chi_square_independence(n_simulations=20, seed=8)
        self.assertTrue(independence["Valid Test"].all())
        self.assertTrue(independence["P-Value"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
