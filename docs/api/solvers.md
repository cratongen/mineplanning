# Solvers

The in-house LP and MIP solvers used by stope selection and pushback width checks are exposed directly. `solve_lp` runs revised dual simplex and `solve_mip` runs branch-and-bound with root clique and odd-cycle cuts. Read [Underground stopes and development](../guide/stopes-and-development.md#solvers) for solver behavior.

::: mineplanning.solve_lp

::: mineplanning.LpResult

::: mineplanning.solve_mip

::: mineplanning.MipSettings

::: mineplanning.MipReport
