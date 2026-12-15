import unittest

import pandas as pd

from estatecnica.tabular import simulate_one_sample_ttest


class OneSampleTTestSimulationTests(unittest.TestCase):
    def test_returns_reproducible_results_and_uses_alpha(self):
        result = simulate_one_sample_ttest(
            sample_size=12, n_simulations=8, alpha=0.1, seed=42
        )
        repeated = simulate_one_sample_ttest(
            sample_size=12, n_simulations=8, alpha=0.1, seed=42
        )

        pd.testing.assert_frame_equal(result, repeated)
        self.assertEqual(len(result), 8)
        self.assertEqual(
            list(result.columns), ["T-Statistic", "P-Value", "Reject Null"]
        )
        self.assertEqual(result["Reject Null"].tolist(), (result["P-Value"] < 0.1).tolist())

    def test_rejects_invalid_inputs(self):
        for kwargs in (
            {"sample_size": 1},
            {"n_simulations": 0},
            {"std_dev": 0},
            {"alpha": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulate_one_sample_ttest(**kwargs)
