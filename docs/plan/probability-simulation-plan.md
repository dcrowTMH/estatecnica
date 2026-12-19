# Probability Models, Queuing, Markov Chains & Simulation Plan

Date: 2026-12-19
Status: Focused helpers implemented; broader plan remains draft
Target Domain: `estatecnica.probability` (or `estatecnica.simulation` — see Open Questions)

## Goal Description

Build a reusable **stochastic modeling and simulation** domain covering:
1. **Parametric Probability & Reliability Models** (Bernoulli, Binomial, Geometric, Poisson, Exponential, Weibull, plus Normal/Lognormal/Gamma/Beta), including MLE fitting and goodness-of-fit diagnostics.
2. **Analytical Queuing Theory** ($M/M/1$, $M/M/c$ Erlang-C, $M/M/c/K$, $M/G/1$, Little's Law, staffing optimization).
3. **Monte Carlo & Prescriptive Simulation** (seeded scenario generation, variance reduction, risk metrics, and simulation-based policy search).
4. **Discrete-Event Simulation (DES)** (pure-Python `heapq` event engine for general multi-server/non-Markovian queues with warm-up trimming and replication CIs).
5. **Markov Chains** (Discrete-Time Markov Chains, steady-state & absorbing chain analysis, mean first-passage times, and optional CTMC matrix exponentials).

---

## Comparison with Industrial Standards

| Capability | Initial Scope | Industrial Standards Added to Plan |
| --- | --- | --- |
| **Distributions** | Bernoulli, Binomial, Geometric, Exponential, Poisson, Weibull | Unified API for PMF/PDF, CDF, quantiles, sampling, **MLE parameter fitting**, **goodness-of-fit tests** (KS, Anderson–Darling, Chi-square GoF, AIC distribution ranking), plus **Weibull survival $S(t)$, hazard $h(t)$, and $B_{10}/B_{50}$ reliability life**. |
| **Queuing Models** | Queuing model | Closed-form **$M/M/1$**, **$M/M/c$ (Erlang-C)**, **$M/M/c/K$ (finite capacity / blocking)**, **$M/G/1$ (Pollaczek–Khinchine)**, and **Erlang-B**, returning $\rho, L, L_q, W, W_q, P_{\text{wait}}, P_{\text{block}}$, SLA $P(W_q \le t)$, **Little's Law verifier**, and **minimum-staffing solver** for target SLA. |
| **Monte Carlo & Prescriptive Simulation** | Simulation, prescriptive simulation | **Quasi-Monte Carlo / Variance Reduction** (`scipy.stats.qmc.LatinHypercube`, Sobol, antithetic variates), **Risk Metrics** (**VaR**, **CVaR / Expected Shortfall**), **Spearman tornado sensitivity**, and **Prescriptive Policy Sweep** (e.g., $(s, S)$ inventory or staffing policies minimizing expected cost / CVaR). |
| **Discrete-Event Simulation (DES)** | Discrete simulation | Pure-Python `heapq` DES engine (zero external dependencies; optional `simpy` adapter later) supporting $G/G/c$ queues, balking/finite buffers, **warm-up period removal**, and **independent replication confidence intervals**. |
| **Markov Chains** | Markov chain | Row-stochastic validation, $n$-step transitions $P^n$, **steady-state distribution**, irreducibility/absorbing state classification, **Fundamental Matrix $N = (I - Q)^{-1}$**, absorption probabilities, expected steps to absorption, **mean first-passage times**, and **CTMC** (`scipy.linalg.expm`) generator support. |

---

## User Review Required

> [!IMPORTANT]
> **Zero-Dependency Discrete-Event Engine (`heapq`) vs. `simpy`**:
> Implementing the core event loop with Python's standard-library `heapq` keeps dependencies lightweight per `AGENTS.md` while supporting general $G/G/c$ queues, priorities, and finite-capacity buffers cleanly. If complex process-interaction coroutines are needed later, `simpy` can be added as an optional extra.

> [!IMPORTANT]
> **Package Naming**:
> This plan proposes `src/estatecnica/probability/` (`distributions.py`, `queuing.py`, `simulation.py`, `discrete_event.py`, `markov.py`, `plotting.py`) so statistical distributions, queuing, Markov chains, and simulation live together cleanly without overloading `tabular` or `time_series`.

---

## Open Questions

1. **Package Name**: Prefer `estatecnica.probability` or `estatecnica.stochastic` / `estatecnica.simulation`?
2. **Continuous-Time Markov Chains (CTMC)**: Include CTMC generator-matrix (`expm(Q * t)` and steady-state $\pi Q = 0$) in Phase 1 alongside DTMC, or defer CTMC to Phase 2?
3. **Weibull Parameterization**: Note `scipy.stats.weibull_min` uses shape $c$ ($k$) and scale $\lambda$; confirm exposing standard reliability engineering names (`shape`, `scale`, `location=0.0`) explicitly to avoid confusion.

---

## Proposed Changes

### 1. Distributions & Reliability Module

#### [NEW] [__init__.py](../../src/estatecnica/probability/__init__.py)
#### [NEW] [distributions.py](../../src/estatecnica/probability/distributions.py)
- `DistributionFitResult` dataclass: `name`, `params`, `aic`, `bic`, `log_likelihood`, `gof_stat`, `gof_pvalue`.
- Registry/wrappers for `"bernoulli"`, `"binomial"`, `"geometric"`, `"poisson"`, `"exponential"`, `"weibull"`, `"normal"`, `"lognormal"`, `"gamma"`, `"beta"`.
- `fit_distribution(data, dist="weibull", ...) -> DistributionFitResult` & `compare_distributions(data, candidates=("normal", "lognormal", "gamma", "weibull", "exponential")) -> pd.DataFrame`.
- `weibull_reliability_summary(shape, scale, times) -> pd.DataFrame` (PDF, CDF, survival $S(t)$, hazard $h(t)$, plus `b10_life`, `b50_life`, `mttf`).

---

### 2. Queuing & Staffing Module

#### [NEW] [queuing.py](../../src/estatecnica/probability/queuing.py)
- `QueueMetricsResult` dataclass: `model`, `arrival_rate`, `service_rate`, `servers`, `capacity`, `utilization`, `p0`, `p_wait`, `p_block`, `l`, `lq`, `w`, `wq`, `effective_arrival_rate`, `stable`.
- `mm1_metrics(arrival_rate, service_rate) -> QueueMetricsResult`
- `mmc_metrics(arrival_rate, service_rate, servers, sla_wait_time=None) -> QueueMetricsResult` (Erlang-C + $P(W_q \le t)$).
- `mmck_metrics(arrival_rate, service_rate, servers, capacity) -> QueueMetricsResult` (finite buffer blocking probability $P_K$ and effective $\lambda_{\text{eff}} = \lambda(1 - P_K)$).
- `mg1_metrics(arrival_rate, service_mean, service_std) -> QueueMetricsResult` (Pollaczek–Khinchine formula).
- `solve_minimum_servers(arrival_rate, service_rate, target_wq=None, target_sla_prob=None, sla_wait_time=None) -> int`.

---

### 3. Monte Carlo, Prescriptive & Discrete-Event Simulation

#### [NEW] [simulation.py](../../src/estatecnica/probability/simulation.py)
- `sample_inputs(distributions, n_scenarios=5000, method="lhs"|"mc"|"sobol", seed=42) -> pd.DataFrame`.
- `monte_carlo_simulate(model_fn, input_distributions, n_scenarios=5000, sampling="lhs", seed=42, alpha=0.05) -> MonteCarloResult` (summary `mean`, `std`, `median`, `var`, `cvar`, `ci_lower`, `ci_upper`, `sensitivity` Spearman rank correlations).
- `prescriptive_policy_search(policy_grid, scenario_eval_fn, input_distributions, n_scenarios=2000, objective="mean", risk_alpha=0.05, seed=42) -> PrescriptiveResult` (evaluates candidate policies across common random numbers CRN and ranks by expected value or CVaR).

#### [NEW] [discrete_event.py](../../src/estatecnica/probability/discrete_event.py)
- Lightweight `heapq` event scheduler (`DESEngine`) & `simulate_queue_des(interarrival_fn, service_fn, servers=1, capacity=None, horizon=1000.0, warmup=100.0, n_replications=20, seed=42) -> DESQueueResult`:
  - Returns per-replication and pooled means + CIs for $L, L_q, W, W_q$, server utilization, and blocking/reneging counts, verifiable directly against analytical $M/M/1$ and $M/M/c$ formulas!

---

### 4. Markov Chains Module

#### [NEW] [markov.py](../../src/estatecnica/probability/markov.py)
- `MarkovChain` class / helpers:
  - Validates square row-stochastic transition matrix $P$ (supports state labels).
  - `n_step_distribution(initial_dist, steps)` / `transition_power(steps)`.
  - `steady_state() -> pd.Series` (left eigenvector solving $\pi P = \pi, \sum \pi_i = 1$).
  - `classify_states() -> Dict` (transient, recurrent, absorbing states).
  - `absorbing_analysis() -> AbsorbingMarkovResult`: canonical decomposition $Q, R$, fundamental matrix $N = (I - Q)^{-1}$, expected steps to absorption $N \mathbf{1}$, absorption probability matrix $B = NR$.
  - `mean_first_passage_times() -> pd.DataFrame` & `simulate_trajectory(initial_state, steps, seed=42) -> list`.

---

### 5. Plotting, Tests, Docs & Showcase

#### [NEW] [plotting.py](../../src/estatecnica/probability/plotting.py)
- `plot_distribution_fit`, `plot_weibull_reliability`, `plot_queue_staffing_curve`, `plot_monte_carlo_distribution` (with VaR/CVaR markers & sensitivity tornado), `plot_markov_trajectory`.
#### [NEW] Tests under `tests/probability/` (`test_distributions.py`, `test_queuing.py`, `test_simulation.py`, `test_discrete_event.py`, `test_markov.py`, `test_plotting.py`).
#### [NEW] Showcase notebooks under `notebooks/showcase/probability/` (`distributions_and_reliability.ipynb`, `queuing_des_and_markov.ipynb`, `prescriptive_simulation.ipynb`).
#### [MODIFY] [repo-structure-spec.md](../../docs/specs/repo-structure-spec.md) & [README.md](../../README.md).

---

## Verification Plan

```bash
uv run python -m unittest discover -s tests/probability -v
uv run python -m unittest discover -s tests -v
```
Key cross-checks in automated tests:
- DES $M/M/1$ & $M/M/c$ simulation averages match analytical `mm1_metrics` / `mmc_metrics` within replication CIs and satisfy Little's Law ($L = \lambda W$, $L_q = \lambda W_q$).
- Absorbing Markov chain simulation averages match analytical $N = (I - Q)^{-1}$ absorption steps and $B = NR$ probabilities.
- LHS variance is strictly lower than naive MC for monotonic functions.
