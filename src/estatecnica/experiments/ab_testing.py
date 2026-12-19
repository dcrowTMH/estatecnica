"""Small, explicit A/B design and continuous-outcome inference helpers."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind, t
from statsmodels.stats.power import TTestIndPower


@dataclass(frozen=True)
class ABDesignResult:
    """Pre-experiment sample sizes for an assumed standardized mean effect."""

    n_control: int
    n_treatment: int
    assumed_mean_difference: float
    assumed_std: float
    alpha: float
    target_power: float


@dataclass(frozen=True)
class ABInferenceResult:
    """Post-experiment estimate and test for a named estimand."""

    method: str
    estimand: str
    estimate: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_control: int
    n_treatment: int


def ab_sample_size(mean_difference, std, alpha=0.05, power=0.8,
                   treatment_to_control=1.0) -> ABDesignResult:
    """Plan independent-arm sample sizes before observing outcomes.

    This uses the usual pooled-variance two-sample t-test approximation.
    """
    if (not np.isfinite(mean_difference) or mean_difference == 0 or
            not np.isfinite(std) or std <= 0 or
            not 0 < alpha < 1 or not 0 < power < 1 or
            not np.isfinite(treatment_to_control) or treatment_to_control <= 0):
        raise ValueError("design inputs require nonzero effect, positive scale/ratio, and probabilities in (0, 1)")
    n_control = ceil(TTestIndPower().solve_power(
        effect_size=abs(mean_difference) / std, alpha=alpha, power=power,
        ratio=treatment_to_control, alternative="two-sided",
    ))
    return ABDesignResult(n_control, ceil(n_control * treatment_to_control),
                          float(mean_difference), float(std), float(alpha), float(power))


def _sample(values, name):
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or len(sample) < 2 or not np.isfinite(sample).all():
        raise ValueError(f"{name} needs at least two finite numeric observations")
    return sample


def ab_continuous_test(control, treatment, method="welch", alpha=0.05,
                       n_bootstrap=2000, random_state=42) -> ABInferenceResult:
    """Estimate a mean difference or rank probability with a matching test.

    Mann–Whitney reports P(treatment > control) + 0.5 P(ties), with a
    percentile bootstrap interval. Its p-value tests distributional equality;
    the reported effect is not labeled as mean lift.
    """
    first, second = _sample(control, "control"), _sample(treatment, "treatment")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if method == "welch":
        test = ttest_ind(second, first, equal_var=False)
        estimate = float(second.mean() - first.mean())
        v1, v0 = second.var(ddof=1) / len(second), first.var(ddof=1) / len(first)
        standard_error = np.sqrt(v1 + v0)
        if standard_error == 0:
            raise ValueError("Welch interval needs nonzero sample variation")
        degrees = (v1 + v0) ** 2 / (v1 ** 2 / (len(second) - 1) + v0 ** 2 / (len(first) - 1))
        distance = t.ppf(1 - alpha / 2, degrees) * standard_error
        return ABInferenceResult(method, "mean_difference", estimate,
                                 float(estimate - distance), float(estimate + distance),
                                 float(test.pvalue), len(first), len(second))
    if method == "mannwhitney":
        if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 100:
            raise ValueError("n_bootstrap must be an integer of at least 100")
        test = mannwhitneyu(second, first, alternative="two-sided")
        estimate = float(test.statistic / (len(second) * len(first)))
        generator = np.random.default_rng(random_state)
        estimates = np.empty(n_bootstrap)
        for position in range(n_bootstrap):
            sampled_treatment = generator.choice(second, len(second), replace=True)
            sampled_control = generator.choice(first, len(first), replace=True)
            estimates[position] = mannwhitneyu(sampled_treatment, sampled_control).statistic / (len(second) * len(first))
        lower, upper = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
        return ABInferenceResult(method, "probability_superiority", estimate,
                                 float(lower), float(upper), float(test.pvalue),
                                 len(first), len(second))
    raise ValueError("method must be 'welch' or 'mannwhitney'")


def sequential_alpha_schedule(look_fractions, alpha=0.05) -> pd.DataFrame:
    """Predeclare fixed interim looks with conservative Bonferroni thresholds.

    At each planned look, compare its valid p-value with ``alpha_per_look``.
    Unplanned extra looks are outside this familywise-error contract.
    """
    fractions = np.asarray(look_fractions, dtype=float)
    if (fractions.ndim != 1 or not len(fractions) or
            not np.isfinite(fractions).all() or
            np.any(fractions <= 0) or np.any(fractions > 1) or
            np.any(np.diff(fractions) <= 0) or fractions[-1] != 1 or
            not 0 < alpha < 1):
        raise ValueError("looks must increase within (0, 1] and end at 1; alpha in (0, 1)")
    return pd.DataFrame({"look": np.arange(1, len(fractions) + 1),
                         "information_fraction": fractions,
                         "alpha_per_look": alpha / len(fractions)})
