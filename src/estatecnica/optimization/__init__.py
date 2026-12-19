"""Linear and mixed-integer optimization wrappers."""

from .linear import OptimizationResult, solve_lp, solve_milp

__all__ = ["OptimizationResult", "solve_lp", "solve_milp"]
