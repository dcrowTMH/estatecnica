# Design of Experiments (DOE), A/B Testing & Multi-Armed Bandits Plan

Date: 2026-12-19
Status: Focused helpers implemented; broader plan remains draft
Target Domain: `estatecnica.experiments` (new top-level domain, as anticipated in [research.md](../../docs/research.md#L593-L601))

## Goal Description

Create a structured experimentation domain (`estatecnica.experiments`) covering **A/B testing**, **classical factorial experimental design (DOE)**, and **multi-armed bandits (MAB)**—combining pre-experiment planning (power/sample size, factorial design matrices), rigorous post-experiment inference (SRM, CUPED, multiple-testing correction, ANOVA), and adaptive sequential allocation simulations.

---

## Comparison with Industrial Standards

| Area | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **A/B Testing (Design & Sanity)** | Basic A/B test | **Power & sample-size calculators** (`TTestIndPower`, `NormalIndPower` for MDE planning), **Sample Ratio Mismatch (SRM)** chi-square guardrail (mandatory in industrial experimentation platforms), and pre-period A/A balance check. |
| **A/B Testing (Inference & Variance Reduction)** | Mean/proportion comparison | **Welch's $t$-test**, **two-proportion $z$-test / Fisher exact**, **Mann–Whitney $U$**, **bootstrap CIs** (for skewed/ratio metrics), and **CUPED** (Deng et al. 2013 pre-experiment covariate variance reduction, reducing sample size 30–50%). |
| **Multiple Metrics & Early Stopping** | Not specified | **Holm–Bonferroni** FWER and **Benjamini–Hochberg FDR** (`statsmodels.stats.multitest.multipletests`), plus **Group Sequential Testing** (Pocock / O'Brien–Fleming alpha spending) or **mSPRT always-valid $p$-values** to prevent invalid peeking. |
| **Factorial DOE** | Factorial design | **$2^k$ full factorial** and **$2^{k-p}$ fractional factorial** design generators (defining relations, resolution, center points for curvature), **Response Surface CCD**, **Latin Hypercube / Randomized Complete Block** designs, and **ANOVA + main-effect / interaction / Pareto effect tables**. |
| **Multi-Armed Bandits** | Multi-arm bandit | Stochastic bandits (**$\epsilon$-Greedy**, **UCB1 / UCB-Tuned**, **Thompson Sampling** with Beta-Bernoulli & Normal-Inverse-Gamma conjugate posteriors), **simulation runner** tracking **cumulative regret**, **simple regret**, and **arm allocation rates**, plus optional **contextual LinUCB** in Phase 2. |

---

## User Review Required

> [!IMPORTANT]
> **New Domain Package (`src/estatecnica/experiments/`)**:
> [research.md](../../docs/research.md#L593-L601) recommends `experiments` as a dedicated domain rather than overloading `tabular`. This plan proposes creating `src/estatecnica/experiments/` following the standard repo layout (`ab_testing.py`, `factorial.py`, `bandits.py`, `plotting.py`, `tests/experiments/`, `notebooks/showcase/experiments/`).

> [!IMPORTANT]
> **Existing Statistics Notebooks**:
> [basic_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/basic_stat_test_simulation.ipynb) and [categorial_stat_test_simulation.ipynb](../../notebooks/showcase/statistics/categorial_stat_test_simulation.ipynb) cover foundational one-sample/two-sample/chi-square tests. `experiments` will build upon `scipy.stats` and `statsmodels.stats` cleanly without breaking existing `tabular.simulate_one_sample_ttest`.

---

## Open Questions

1. **Package Placement**: Confirm creating `src/estatecnica/experiments/` (with `tests/experiments/` and `notebooks/showcase/experiments/`) as a peer to `time_series` and `tabular`?
2. **Sequential Testing Method**: For A/B early-stopping protection, do you prefer **Group Sequential boundaries** (fixed interim looks with O'Brien–Fleming spending) or **Always-Valid Confidence Sequences (mSPRT)** for continuous monitoring, or both?
3. **Contextual Bandits**: Should **LinUCB** (contextual bandit) be included in Phase 1 or deferred to Phase 2 after Beta/Gaussian Thompson Sampling & UCB1?

---

## Proposed Changes

### 1. Package Skeleton & A/B Testing Module

#### [NEW] [__init__.py](../../src/estatecnica/experiments/__init__.py)
#### [NEW] [ab_testing.py](../../src/estatecnica/experiments/ab_testing.py)
- **Planning & Guardrails**:
  - `ab_sample_size(baseline_rate=None, mde=None, mean_diff=None, std=None, alpha=0.05, power=0.8, ratio=1.0, two_sided=True) -> SampleSizeResult`
  - `check_srm(observed_counts: Sequence[int], expected_ratios: Optional[Sequence[float]] = None, alpha: float = 0.001) -> SRMResult` (chi-square goodness-of-fit guardrail).
- **Hypothesis Testing & Variance Reduction**:
  - `ABTestResult` dataclass: `test_name`, `control_mean`, `treatment_mean`, `absolute_lift`, `relative_lift`, `ci_lower`, `ci_upper`, `statistic`, `pvalue`, `power_achieved`, `n_control`, `n_treatment`.
  - `ab_proportion_test(success_control, n_control, success_treatment, n_treatment, alpha=0.05, method="ztest"|"fisher") -> ABTestResult`
  - `ab_continuous_test(control, treatment, alpha=0.05, method="welch"|"mannwhitney"|"bootstrap", n_bootstrap=2000, seed=42) -> ABTestResult`
  - `cuped_adjust(metric, covariate, group) -> CupedResult` (computes $\theta = \text{Cov}(Y, X)/\text{Var}(X)$ pooled pre-experiment adjustment and reports variance reduction %).
  - `adjust_multiple_tests(pvalues, method="fdr_bh", alpha=0.05) -> pd.DataFrame` (wraps `multipletests` for `"holm"`, `"bonferroni"`, `"fdr_bh"`).
  - `sequential_z_boundary(look_fractions, alpha=0.05, spending="obrien_fleming"|"pocock") -> pd.DataFrame`.

---

### 2. Factorial & Classical DOE Module

#### [NEW] [factorial.py](../../src/estatecnica/experiments/factorial.py)
- `full_factorial_design(factors: Mapping[str, Sequence[Any]], center_points: int = 0, randomize: bool = True, seed: int = 42) -> pd.DataFrame` (supports $2^k$ coded/decoded and general multi-level full factorial).
- `fractional_factorial_2level(n_factors: int, generators: Optional[Sequence[str]] = None, factor_names: Optional[Sequence[str]] = None, randomize: bool = True, seed: int = 42) -> FactorialDesignResult` (returns design matrix, alias structure, resolution).
- `analyze_factorial_experiment(design_df, response, factors, max_interaction_order=2) -> FactorialAnalysisResult` (coded effect estimates, standardized effects, ANOVA table, $R^2$, interaction summaries).

---

### 3. Multi-Armed Bandits Module

#### [NEW] [bandits.py](../../src/estatecnica/experiments/bandits.py)
- Consistent policy interface (`select_arm()`, `update(arm, reward)`, `arm_summary() -> pd.DataFrame`):
  - `EpsilonGreedyBandit(n_arms, epsilon=0.1, decay=0.0, seed=42)`
  - `UCB1Bandit(n_arms, exploration_coef=2.0, seed=42)`
  - `ThompsonSamplingBandit(n_arms, reward_type="bernoulli"|"gaussian", prior_params=None, seed=42)`
- `simulate_bandit(policy, true_means, n_rounds=1000, reward_type="bernoulli", reward_stds=1.0, seed=42) -> BanditSimulationResult`: returns `history` DataFrame (`round`, `arm`, `reward`, `optimal_reward`, `instant_regret`, `cumulative_regret`), `final_summary`, `total_regret`, `optimal_arm_rate`.

---

### 4. Plotting, Tests, Docs & Showcase

#### [NEW] [plotting.py](../../src/estatecnica/experiments/plotting.py)
- `plot_ab_results(results: Sequence[ABTestResult], ax=None, show=True)` (lift + CI forest plot).
- `plot_factorial_effects(analysis: FactorialAnalysisResult, axes=None, show=True)` (Pareto chart of standardized effects + interaction plot).
- `plot_bandit_regret(sim_results: Mapping[str, BanditSimulationResult], axes=None, show=True)` (cumulative regret & optimal-arm selection rate over rounds).

#### [NEW] Tests & Showcase Notebooks
- [NEW] `tests/experiments/test_ab_testing.py`, `test_factorial.py`, `test_bandits.py`, `test_plotting.py`.
- [NEW] `notebooks/showcase/experiments/ab_testing_and_cuped.ipynb`, `factorial_and_bandits.ipynb`.
- [MODIFY] [repo-structure-spec.md](../../docs/specs/repo-structure-spec.md) & [README.md](../../README.md).

---

## Verification Plan

```bash
uv run python -m unittest discover -s tests/experiments -v
uv run python -m unittest discover -s tests -v
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/experiments/ab_testing_and_cuped.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/showcase/experiments/factorial_and_bandits.ipynb
```
