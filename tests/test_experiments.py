import unittest

from estatecnica.experiments import (ab_continuous_test, ab_sample_size,
                                     sequential_alpha_schedule)


class ExperimentTests(unittest.TestCase):
    def test_ab_design_and_inference_have_distinct_estimands(self):
        design = ab_sample_size(1.0, 2.0)
        self.assertGreater(design.n_control, 0)
        control = [1., 2., 3., 4., 5.]
        treatment = [2., 3., 4., 5., 6.]
        welch = ab_continuous_test(control, treatment)
        rank = ab_continuous_test(control, treatment, method="mannwhitney",
                                  n_bootstrap=100, random_state=2)
        self.assertEqual(welch.estimand, "mean_difference")
        self.assertAlmostEqual(welch.estimate, 1.0)
        self.assertEqual(rank.estimand, "probability_superiority")
        self.assertGreater(rank.estimate, 0.5)
        self.assertFalse(hasattr(welch, "power_achieved"))
        schedule = sequential_alpha_schedule([0.5, 1.0])
        self.assertEqual(schedule.alpha_per_look.tolist(), [0.025, 0.025])


if __name__ == "__main__":
    unittest.main()
