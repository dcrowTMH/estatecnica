import unittest

from estatecnica.optimization import solve_lp, solve_milp


class OptimizationTests(unittest.TestCase):
    def test_lp_duals_and_milp_bounds_are_separate(self):
        lp = solve_lp([1.0, 1.0], A_ub=[[1.0, 1.0]], b_ub=[1.5],
                      bounds=[(0, 1), (0, 1)], maximize=True)
        integer = solve_milp([1.0, 1.0], [1, 1], A_ub=[[1.0, 1.0]],
                             b_ub=[1.5], bounds=[(0, 1), (0, 1)], maximize=True)
        self.assertTrue(lp.success)
        self.assertTrue(integer.success)
        self.assertAlmostEqual(lp.objective_value, 1.5)
        self.assertAlmostEqual(lp.duals["ub_0"], 1.0)
        self.assertAlmostEqual(integer.objective_value, 1.0)
        self.assertIsNone(integer.duals)
        self.assertIsNotNone(integer.mip_gap)
        impossible = solve_lp([1.0], A_ub=[[1.0]], b_ub=[-1.0])
        self.assertFalse(impossible.success)
        self.assertIsNone(impossible.solution)


if __name__ == "__main__":
    unittest.main()
