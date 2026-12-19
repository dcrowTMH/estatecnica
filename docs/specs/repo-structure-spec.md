# Repo Structure Spec

Date: 2026-12-15
Status: Active working spec

## Purpose

This document defines the intended repository structure for `estatecnica`.

The repository is a personal statistical analysis toolkit with a reusable package
layout. The structure should support notebook-driven exploration, but the
implementation layer must live in the package under `src/`.

## Top-Level Layout

```text
estatecnica/
  src/
    estatecnica/
      core/
      time_series/
      tabular/
      categorical/
  tests/
    time_series/
    tabular/
    categorical/
  notebooks/
    showcase/
    experiments/
  data/
    sample/
  docs/
    specs/
    history/
  README.md
  pyproject.toml
```

## Structure Rules

- `src/estatecnica/` is the implementation layer.
- `tests/` mirrors the package layout.
- `notebooks/` is for showcase, experiments, and usage reminders.
- `data/sample/` stores small example datasets only.
- `docs/specs/` stores local design specifications.
- `docs/history/` stores local refactor and change summaries.
- `uv` is the default environment and dependency manager for the repository.

## Domain Pattern

Each domain should follow the same general structure where applicable:

- `transforms.py`
- `stats_tests.py`
- `plotting.py`
- `analysis.py`

Optional domain modules:

- `simulation.py`
- `forecast.py`
- `modeling.py`
- `features.py`
- `classification.py`
- `clustering.py`

## Shared Layer

`src/estatecnica/core/` contains shared inference results and input validation,
and remains the home for cross-domain concerns such as:

- shared exception types
- shared validation helpers
- shared result types
- common interfaces or protocols

Time-series-specific assumptions must not be moved into `core/`.

## Notebook Policy

- notebooks must import from the package, not contain unique implementation logic
- if notebook logic becomes reusable, it should be promoted into `src/`
- notebooks remain valuable as showcase and usage references
- showcase notebooks should live under `notebooks/showcase/<domain-or-topic>/`

## Migration Policy

- migrate the smallest stable unit first
- prefer pure functions before facades/classes
- avoid moving notebook printing behavior directly into library code
- keep old exploratory modules as temporary references only until parity is reached

## Current State

- `time_series` provides analysis, forecasting, simulation, transforms, tests,
  and plotting.
- `tabular` provides a t-test simulation, SVM and KNN classification,
  K-means clustering, model-selection summaries, and plotting.
- `categorical` provides reusable contingency, proportion, and paired binary
  tests plus plotting helpers; `core` provides shared result types and
  validation. Further statistical methods remain tracked in
  [the inference plan](../plan/parametric-nonparametric-plan.md).
- the legacy `time_series_analysis/` reference tree has been removed after migration

The tabular model API and notebook usage contract are described in
`tabular-modeling-spec.md` and `tabular-notebook-agent-guide.md`.

## Near-Term Follow-Ups

1. Rewrite the public README to match the new structure.
2. Continue refining notebooks around `src/estatecnica/...` imports and usage patterns.
3. Decide whether `analysis.py` should eventually be split further into `modeling.py` or `features.py`.
4. Extend `tabular` from its initial classification and clustering tools as
   stable use cases emerge.
