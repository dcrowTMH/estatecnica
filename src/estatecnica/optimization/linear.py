"""Named LP and MILP interfaces with distinct sensitivity contracts."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass(frozen=True)
class OptimizationResult:
    """Solver result; duals are available only for successful LPs."""

    kind: str
    success: bool
    status: int
    message: str
    objective_value: Optional[float]
    solution: Optional[pd.Series]
    duals: Optional[pd.Series]
    mip_dual_bound: Optional[float]
    mip_gap: Optional[float]


def _objective(c, var_names, maximize):
    if isinstance(c, pd.Series):
        names = list(c.index) if var_names is None else list(var_names)
    else:
        names = list(range(len(c))) if var_names is None else list(var_names)
    values = np.asarray(c, dtype=float)
    if values.ndim != 1 or not len(values) or len(names) != len(values) or len(set(names)) != len(names) or not np.isfinite(values).all():
        raise ValueError("c must be a finite vector with distinct variable names")
    if not isinstance(maximize, bool):
        raise ValueError("maximize must be Boolean")
    return values, names, -values if maximize else values


def _constraint(A, b, n_variables, label):
    if A is None and b is None:
        return None, None
    if A is None or b is None:
        raise ValueError(f"{label} requires both matrix and right-hand side")
    matrix = np.asarray(A, dtype=float)
    values = np.asarray(b, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[1] != n_variables or
            values.shape != (matrix.shape[0],) or
            not np.isfinite(matrix).all() or not np.isfinite(values).all()):
        raise ValueError(f"{label} has invalid dimensions or nonfinite values")
    return matrix, values


def _bounds(bounds, n_variables):
    if bounds is None:
        return [(0, None)] * n_variables
    if len(bounds) != n_variables:
        raise ValueError("bounds must contain one pair per variable")
    return bounds


def solve_lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
             bounds=None, var_names=None, maximize=False) -> OptimizationResult:
    """Solve an LP; duals are derivatives of the reported objective to RHS."""
    values, names, objective = _objective(c, var_names, maximize)
    upper_matrix, upper_rhs = _constraint(A_ub, b_ub, len(values), "A_ub/b_ub")
    equal_matrix, equal_rhs = _constraint(A_eq, b_eq, len(values), "A_eq/b_eq")
    result = linprog(objective, A_ub=upper_matrix, b_ub=upper_rhs,
                     A_eq=equal_matrix, b_eq=equal_rhs,
                     bounds=_bounds(bounds, len(values)), method="highs")
    if not result.success:
        return OptimizationResult("lp", False, int(result.status), result.message,
                                  None, None, None, None, None)
    sign = -1 if maximize else 1
    dual_parts = []
    if upper_matrix is not None:
        dual_parts.extend((f"ub_{i}", sign * value)
                          for i, value in enumerate(result.ineqlin.marginals))
    if equal_matrix is not None:
        dual_parts.extend((f"eq_{i}", sign * value)
                          for i, value in enumerate(result.eqlin.marginals))
    return OptimizationResult(
        "lp", True, int(result.status), result.message, sign * float(result.fun),
        pd.Series(result.x, index=names, name="value"),
        pd.Series(dict(dual_parts), dtype=float, name="rhs_marginal"), None, None,
    )


def solve_milp(c, integrality, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
               bounds=None, var_names=None, maximize=False,
               time_limit=None) -> OptimizationResult:
    """Solve a MILP; return incumbent, bound and gap, never LP duals."""
    values, names, objective = _objective(c, var_names, maximize)
    flags = np.asarray(integrality)
    if flags.shape != values.shape or not np.isin(flags, [0, 1]).all():
        raise ValueError("integrality must contain one 0/1 flag per variable")
    upper_matrix, upper_rhs = _constraint(A_ub, b_ub, len(values), "A_ub/b_ub")
    equal_matrix, equal_rhs = _constraint(A_eq, b_eq, len(values), "A_eq/b_eq")
    pairs = _bounds(bounds, len(values))
    lower = np.asarray([0 if pair[0] is None else pair[0] for pair in pairs], dtype=float)
    upper = np.asarray([np.inf if pair[1] is None else pair[1] for pair in pairs], dtype=float)
    if not np.isfinite(lower).all() or np.isnan(upper).any() or np.any(lower > upper):
        raise ValueError("bounds must have finite lower values and upper >= lower")
    constraints = []
    if upper_matrix is not None:
        constraints.append(LinearConstraint(upper_matrix, -np.inf, upper_rhs))
    if equal_matrix is not None:
        constraints.append(LinearConstraint(equal_matrix, equal_rhs, equal_rhs))
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive and finite")
    options = {} if time_limit is None else {"time_limit": float(time_limit)}
    result = milp(objective, integrality=flags, bounds=Bounds(lower, upper),
                  constraints=constraints, options=options)
    sign = -1 if maximize else 1
    return OptimizationResult(
        "milp", bool(result.success), int(result.status), result.message,
        sign * float(result.fun) if result.fun is not None else None,
        pd.Series(result.x, index=names, name="value") if result.x is not None else None,
        None,
        sign * float(result.mip_dual_bound) if result.mip_dual_bound is not None else None,
        float(result.mip_gap) if result.mip_gap is not None else None,
    )
