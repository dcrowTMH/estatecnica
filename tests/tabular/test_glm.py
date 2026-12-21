"""Binary logit and log-linked GLM inference on known data processes."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estatecnica.tabular import (fit_glm_summary, fit_logit_summary,
                                 plot_glm_coefficient_intervals)


class GlmTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(36)
        self.x = self.rng.normal(size=700)
        self.X = pd.DataFrame({"x": self.x}, index=pd.RangeIndex(100, 800))

    def test_logit_odds_ratio_and_robust_intervals(self):
        probability = 1 / (1 + np.exp(-(-0.4 + 1.1*self.x)))
        y = pd.Series(self.rng.binomial(1, probability), index=self.X.index)
        result = fit_logit_summary(self.X, y)
        robust = fit_logit_summary(self.X, y, cov_type="HC3")
        self.assertEqual(result.family, "binomial")
        self.assertEqual(result.link, "logit")
        self.assertAlmostEqual(result.coefficients.loc["x", "exp_estimate"],
                               np.exp(1.1), delta=0.6)
        self.assertTrue(0 < result.pseudo_r_squared < 1)
        self.assertTrue(((result.fitted > 0) & (result.fitted < 1)).all())
        self.assertNotAlmostEqual(result.coefficients.loc["x", "std_error"],
                                  robust.coefficients.loc["x", "std_error"])
        with self.assertRaisesRegex(ValueError, "both 0 and 1"):
            fit_logit_summary(self.X, pd.Series(np.ones(len(self.X)), index=self.X.index))
        ordered = pd.DataFrame({"x": np.arange(30, dtype=float)})
        separated = pd.Series(np.r_[np.zeros(15), np.ones(15)])
        with self.assertRaisesRegex(ValueError, "separation"):
            fit_logit_summary(ordered, separated)

    def test_poisson_exposure_and_dispersion(self):
        exposure = pd.Series(np.exp(0.5*self.x + 0.3), index=self.X.index)
        rate = np.exp(0.2 + 0.7*self.x)
        y = pd.Series(self.rng.poisson(exposure.to_numpy()*rate), index=self.X.index)
        result = fit_glm_summary(self.X, y, exposure=exposure)
        self.assertEqual(result.family, "poisson")
        self.assertAlmostEqual(result.coefficients.loc["x", "estimate"], 0.7, delta=0.15)
        self.assertAlmostEqual(result.coefficients.loc["x", "exp_estimate"],
                               np.exp(0.7), delta=0.3)
        self.assertEqual(result.n_observations, len(y))
        offset = np.log(exposure)
        from_offset = fit_glm_summary(self.X, y, offset=offset)
        self.assertAlmostEqual(from_offset.coefficients.loc["x", "estimate"],
                               result.coefficients.loc["x", "estimate"], places=6)
        overdispersed = pd.Series(self.rng.negative_binomial(2, 2/(2+4*rate)),
                                  index=self.X.index)
        flagged = fit_glm_summary(self.X, overdispersed)
        self.assertTrue(flagged.overdispersed)
        with self.assertRaisesRegex(ValueError, "integer counts"):
            fit_glm_summary(self.X, y + 0.25)
        with self.assertRaisesRegex(ValueError, "exposure"):
            fit_glm_summary(self.X, y, exposure=exposure.iloc[::-1])

    def test_gamma_positive_outcome(self):
        mean = np.exp(0.4 + 0.5*self.x)
        y = pd.Series(self.rng.gamma(shape=4, scale=mean/4), index=self.X.index)
        result = fit_glm_summary(self.X, y, family="gamma")
        self.assertEqual(result.link, "log")
        self.assertAlmostEqual(result.coefficients.loc["x", "estimate"], 0.5, delta=0.12)
        self.assertFalse(result.overdispersed)
        self.assertTrue(np.isfinite(result.coefficients.to_numpy(dtype=float)).all())
        ax = plot_glm_coefficient_intervals(result, show=False)
        self.assertEqual(ax.get_xscale(), "log")
        plt.close("all")
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            fit_glm_summary(self.X, y * 0, family="gamma")
        with self.assertRaisesRegex(ValueError, "family"):
            fit_glm_summary(self.X, y, family="unknown")
        with self.assertRaisesRegex(ValueError, "only for Poisson"):
            fit_glm_summary(self.X, y, family="gamma", exposure=np.ones(len(y)))


if __name__ == "__main__":
    unittest.main()
