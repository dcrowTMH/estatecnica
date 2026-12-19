"""Categorical-data utilities for estatecnica."""

from .stats_tests import (chi_square_goodness_of_fit, chi_square_independence_test,
                          cochrans_q_test, fisher_exact_test, mcnemar_test,
                          odds_ratio_and_risk_ratio, one_sample_proportion_test,
                          simulate_chi_square_gof, simulate_chi_square_independence,
                          simulate_proportion_test, simulate_two_sample_proportion_test,
                          two_sample_proportion_test)
from .transforms import collapse_rare_categories, contingency_table, proportion_table
from .plotting import plot_contingency_residuals, plot_proportion_intervals

__all__ = ["chi_square_goodness_of_fit", "chi_square_independence_test",
           "cochrans_q_test", "collapse_rare_categories", "contingency_table",
           "fisher_exact_test", "mcnemar_test", "odds_ratio_and_risk_ratio",
           "one_sample_proportion_test", "proportion_table",
           "two_sample_proportion_test", "simulate_chi_square_gof",
           "simulate_chi_square_independence", "simulate_proportion_test",
           "simulate_two_sample_proportion_test",
           "plot_contingency_residuals",
           "plot_proportion_intervals"]
