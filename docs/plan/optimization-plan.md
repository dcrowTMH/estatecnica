# Optimization & Mathematical Programming Implementation Plan

Date: 2026-12-19
Status: Focused helpers implemented; broader plan remains draft
Target Domain: `estatecnica.optimization` (new domain package) + statistical/classification links into `tabular`

## Goal Description

Create a reusable **optimization and prescriptive analytics** domain (`estatecnica.optimization`) powered by the HiGHS LP/MILP solvers and SLSQP/trust-constr nonlinear optimizers already built into `scipy>=1.13.1`, covering:
1. **Linear Programming (LP)** and **Integer / Binary Mixed-Integer Linear Programming (MILP)** with named variables, logical/binary constraints, and LP sensitivity diagnostics.
2. **Element / Canonical Operations Research Models** (knapsack/capital budgeting, assignment/matching, facility location, network flow, Markowitz portfolio QP).
3. **Optimization-Based Statistical & Classification Models** (exact $L_1$/LAD regression, quantile regression, minimax/$L_\infty$ regression, constrained least squares, cost-sensitive threshold & constrained classification).
4. **Stochastic & Risk-Aware Optimization** (two-stage stochastic programming with recourse, Sample Average Approximation SAA, CVaR optimization, EVPI & VSS metrics).

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **LP & MILP Solvers** | Linear programming, integer programming, binary constraints | Build directly on **`scipy.optimize.linprog` (HiGHS)** and **`scipy.optimize.milp` (HiGHS branch-and-cut)** — zero new dependencies! Provide **named variable/constraint wrappers**, explicit feasibility/boundedness status reporting, **LP dual shadow prices, slack, and reduced costs** (sensitivity analysis), and **MILP optimality gap + time limit**. |
| **Element / Binary Modeling** | Element optimization model, binary constraints | Ready-to-use canonical builders + logical constraint helpers (`add_cardinality_constraint`, `add_implication_big_m` with tight bounds): **Knapsack**, **Assignment / Bipartite Matching**, **Set Cover / Facility Location**, and **Minimum-Cost Network Flow**. |
| **Optimization-Based Statistics** | Optimizational statistical model | **Exact L1 / LAD Regression** via `linprog`, **Quantile Regression** via `linprog`, **Minimax ($L_\infty$) Regression**, **Non-Negative / Box-Constrained Least Squares (`lsq_linear`)**, and **Markowitz Mean-Variance QP** (efficient frontier via `minimize` SLSQP). |
| **Classification Optimization** | Classification optimization | Complement existing [HardMarginSVM](../../src/estatecnica/tabular/classification.py#L19-L167) with **Cost-Sensitive Bayes Threshold Optimizer** (`optimize_cost_threshold` using FP/FN cost matrix) and **Constrained Classification** (maximizing expected utility / recall subject to precision, budget/capacity, or group-rate bounds via LP). |
| **Stochastic Optimization** | Stochastic optimization | **Two-Stage Stochastic LP/MILP with Recourse** (deterministic equivalent across weighted scenarios), **Rockafellar–Uryasev CVaR Linear Program** (convex tail-risk optimization), **Sample Average Approximation (SAA)** with out-of-sample stability check, and standard **EVPI** (Expected Value of Perfect Information) & **VSS** (Value of Stochastic Solution) diagnostics. |

---

## User Review Required

> [!IMPORTANT]
> **Zero New Dependencies (`scipy.optimize` HiGHS) vs. `cvxpy` / `pulp` / `ortools`**:
> `scipy 1.13.1` embeds the industrial-grade **HiGHS** solver for both LP (`linprog`) and MILP (`milp`) plus `lsq_linear` and `minimize` (`SLSQP`/`trust-constr`). Implementing named-variable builders directly over `scipy.optimize` avoids adding heavy solver dependencies per `AGENTS.md`. If large-scale algebraic modeling (`>50k` variables) is needed later, a `cvxpy` or `highspy` adapter can be layered cleanly.

> [!IMPORTANT]
> **Explicit Solver Status & Infeasibility Contract**:
> Optimizers must never silently return zero vectors on infeasible or unbounded problems. Every solver returns an `OptimizationResult` dataclass containing `success`, `status_code`, `message`, `objective_value`, `solution: pd.Series`, and `diagnostics` (dual marginals / slack / MILP gap), raising `ValueError` when strict mode is requested or reporting status cleanly for inspection.

---

## Open Questions

1. **Package Placement**: Confirm creating `src/estatecnica/optimization/` (with `linear.py`, `combinatorial.py`, `statistical.py`, `stochastic.py`, `plotting.py`) and keeping `tabular/classification.py`'s `HardMarginSVM` where it is?
2. **Model Builder Ergonomics**: Would you like a lightweight named-variable builder class (`OptimizationProblem` where you do `prob.add_vars(["x", "y"], bounds=..., binary=...)`, `prob.add_constraint(...)`, `prob.solve()`) on top of `linprog`/`milp`, in addition to array/DataFrame function entry points?
3. **Portfolio / QP Support**: Confirm including convex QP (Markowitz efficient frontier via `scipy.optimize.minimize` SLSQP) alongside LP/MILP in Phase 1?

---

## Proposed Changes

### 1. Core Linear, MILP & Sensitivity Layer

#### [NEW] [__init__.py](../../src/estatecnica/optimization/__init__.py)
#### [NEW] [linear.py](../../src/estatecnica/optimization/linear.py)
- `OptimizationResult` dataclass: `success`, `status`, `message`, `objective_value`, `variables: pd.Series`, `slack: Optional[pd.Series]`, `duals: Optional[pd.Series]`, `reduced_costs: Optional[pd.Series]`, `mip_gap: Optional[float]`, `metadata: Dict[str, Any]`.
- `LinearModel` / `MixedIntegerModel` builder (supports named variables, `sense="min"|"max"`, linear inequality/equality constraints, binary/integer integrality flags, and big-$M$ logical helpers `either_or` / `at_most_k` / `if_then`).
- `solve_lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, var_names=None, sense="min") -> OptimizationResult` (with full HiGHS duals & slack).
- `solve_milp(c, integrality, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, var_names=None, sense="min", time_limit=None) -> OptimizationResult`.

---

### 2. Canonical Binary & Combinatorial Templates

#### [NEW] [combinatorial.py](../../src/estatecnica/optimization/combinatorial.py)
- `solve_knapsack(values, weights, capacity, item_names=None, cardinality_limit=None) -> OptimizationResult`
- `solve_assignment(cost_matrix: pd.DataFrame | np.ndarray, maximize=False) -> OptimizationResult` (also wraps `linear_sum_assignment` / MILP with side constraints).
- `solve_facility_location(fixed_costs, transport_costs, demands, capacities=None) -> OptimizationResult` (binary open/close variables + continuous/integer flow constraints).
- `solve_min_cost_flow(edges_df, supply_series) -> OptimizationResult`.

---

### 3. Optimization-Based Statistical & Classification Models

#### [NEW] [statistical.py](../../src/estatecnica/optimization/statistical.py)
- **Optimization-Based Regression (`BaseEstimator`, `RegressorMixin`)**:
  - `QuantileLPRegressor(quantile=0.5, fit_intercept=True, alpha_l1=0.0)` (exact LP formulation for $L_1$/LAD at `quantile=0.5` and arbitrary quantiles via HiGHS `linprog`, plus optional $L_1$ regularization).
  - `MinimaxRegressor(fit_intercept=True)` (minimizes $\max_i |y_i - \hat{y}_i|$ via LP).
  - `ConstrainedLinearRegressor(bounds=None, sum_to_one=False, fit_intercept=True)` (via `scipy.optimize.lsq_linear` / SLSQP).
- **Classification & Portfolio Optimization**:
  - `optimize_cost_threshold(y_true, positive_probabilities, fp_cost=1.0, fn_cost=1.0, positive_label=1) -> pd.DataFrame` (finds exact expected-cost minimizing threshold and cost curve across thresholds).
  - `optimize_constrained_selection(scores, capacity, group_labels=None, min_group_share=None, cost_per_unit=None) -> OptimizationResult` (binary/LP decision optimization selecting top candidates under budget & fairness/quota constraints).
  - `markowitz_portfolio(expected_returns, cov_matrix, target_return=None, risk_aversion=None, max_weight=1.0, allow_short=False) -> OptimizationResult` & `efficient_frontier(...) -> pd.DataFrame`.

---

### 4. Stochastic & Risk-Aware Optimization

#### [NEW] [stochastic.py](../../src/estatecnica/optimization/stochastic.py)
- `TwoStageResult` dataclass: `first_stage: pd.Series`, `second_stage_by_scenario: pd.DataFrame`, `expected_objective`, `scenario_objectives: pd.Series`, `vss: Optional[float]`, `evpi: Optional[float]`.
- `solve_two_stage_lp(c_first, A_first, b_first, scenario_probs, scenario_recourse_builder, ...) -> TwoStageResult` (constructs block-angular deterministic equivalent solved by HiGHS, plus computes **VSS** vs expected-value mean solution and **EVPI** vs wait-and-see!).
- `solve_newsvendor(unit_cost, selling_price, salvage_value, demand_samples) -> Dict[str, float]` (exact critical-fractile + empirical sample optimization + CVaR trade-off).
- `optimize_cvar_portfolio(scenario_returns: pd.DataFrame, alpha=0.95, target_return=None, max_weight=1.0) -> OptimizationResult` (exact Rockafellar–Uryasev LP formulation via `linprog`).

---

### 5. Plotting, Tests, Docs & Showcase

#### [NEW] [plotting.py](../../src/estatecnica/optimization/plotting.py)
- `plot_efficient_frontier(frontier_df, optimal_point=None, ax=None, show=True)`
- `plot_cost_threshold_curve(cost_df, ax=None, show=True)`
- `plot_stochastic_scenario_outcomes(result: TwoStageResult, ax=None, show=True)`

#### [NEW] Tests & Showcase Notebooks
- [NEW] `tests/optimization/`: `test_linear.py`, `test_combinatorial.py`, `test_statistical.py`, `test_stochastic.py`, `test_plotting.py`.
- [NEW] `notebooks/showcase/optimization/`: `lp_milp_and_sensitivity.ipynb`, `statistical_and_stochastic_optimization.ipynb`.
- [MODIFY] [repo-structure-spec.md](../../docs/specs/repo-structure-spec.md) & [README.md](../../README.md).

---

## Verification Plan

```bash
uv run python -m unittest discover -s tests/optimization -v
uv run python -m unittest discover -s tests -v
```
Key verification checks:
- LP dual shadow prices match finite-difference objective perturbation $\Delta z^* / \Delta b_i$.
- `QuantileLPRegressor(quantile=0.5)` matches `statsmodels.QuantReg(..., q=0.5)` on synthetic linear data.
- `TwoStageResult` satisfies `EVPI >= 0` and `VSS >= 0` (within solver tolerance) on standard stochastic recourse benchmarks.
- `optimize_cvar_portfolio` achieves lower tail loss than equal-weight or unhedged allocation on stressed scenarios.
