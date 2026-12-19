"""Replicated comparisons of unit-cube sampling designs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc


@dataclass(frozen=True)
class SamplingComparison:
    """Per-repetition estimates and descriptive error summaries."""

    repetitions: pd.DataFrame
    summary: pd.DataFrame


def compare_sampling_methods(func, dimensions, reference, n_samples=128,
                             n_repetitions=30, random_state=42) -> SamplingComparison:
    """Compare MC and Latin hypercube integration over a unit cube.

    ``func(points)`` must return one finite value per point. The supplied
    ``reference`` is a known or independently estimated integral. Results
    describe repeated errors; they do not assert that LHS wins every run.
    """
    for name, value, minimum in (("dimensions", dimensions, 1),
                                 ("n_samples", n_samples, 2),
                                 ("n_repetitions", n_repetitions, 2)):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if not np.isfinite(reference):
        raise ValueError("reference must be finite")
    master = np.random.default_rng(random_state)
    rows = []
    for repetition in range(n_repetitions):
        for method in ("mc", "lhs"):
            seed = int(master.integers(0, 2**32))
            points = (np.random.default_rng(seed).uniform(size=(n_samples, dimensions))
                      if method == "mc" else
                      qmc.LatinHypercube(dimensions, seed=seed).random(n_samples))
            values = np.asarray(func(points), dtype=float)
            if values.shape != (n_samples,) or not np.isfinite(values).all():
                raise ValueError("func must return one finite value per point")
            estimate = float(values.mean())
            rows.append({"repetition": repetition, "method": method,
                         "estimate": estimate, "absolute_error": abs(estimate - reference)})
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby("method", sort=False).agg(
        mean_estimate=("estimate", "mean"),
        mean_absolute_error=("absolute_error", "mean"),
        std_absolute_error=("absolute_error", "std"),
        p05_absolute_error=("absolute_error", lambda values: values.quantile(0.05)),
        p95_absolute_error=("absolute_error", lambda values: values.quantile(0.95)),
    )
    return SamplingComparison(repeats, summary)
