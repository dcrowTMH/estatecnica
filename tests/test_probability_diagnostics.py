import unittest

import numpy as np

from estatecnica.probability import compare_sampling_methods, fitted_distribution_gof


class ProbabilityDiagnosticsTests(unittest.TestCase):
    def test_fitted_goodness_of_fit_is_reproducible(self):
        data = np.random.default_rng(7).normal(3, 2, 50)
        first = fitted_distribution_gof(data, statistic="ks", n_mc_samples=199,
                                         random_state=3)
        second = fitted_distribution_gof(data, statistic="ks", n_mc_samples=199,
                                          random_state=3)
        self.assertEqual(first, second)
        self.assertEqual(first.distribution, "normal")
        self.assertIn("loc", first.fitted_parameters)
        self.assertGreater(first.p_value, 0)
        self.assertLessEqual(first.p_value, 1)
        with self.assertRaisesRegex(ValueError, "at least eight"):
            fitted_distribution_gof(data[:3])

    def test_sampling_comparison_reports_repeated_errors(self):
        function = lambda points: points[:, 0] ** 2
        first = compare_sampling_methods(function, 1, reference=1 / 3,
                                         n_samples=16, n_repetitions=8, random_state=4)
        second = compare_sampling_methods(function, 1, reference=1 / 3,
                                          n_samples=16, n_repetitions=8, random_state=4)
        self.assertTrue(first.repetitions.equals(second.repetitions))
        self.assertEqual(len(first.repetitions), 16)
        self.assertEqual(set(first.summary.index), {"mc", "lhs"})
        self.assertTrue(np.isfinite(first.summary.to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
