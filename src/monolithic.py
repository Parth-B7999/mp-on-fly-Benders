"""
monolithic.py — Extensive-form (monolithic) solver for HW3.

Directly translates flexmachine-int.jl to Pyomo + Gurobi.
Used as the correctness baseline for all decomposition methods.

Usage:
    python monolithic.py [data_file]
    python monolithic.py data/small_example.txt
"""

import sys
import time
import pyomo.environ as pe
from pyomo.opt import SolverFactory

from data import readdata, OptData


def build_and_solve_monolithic(data: OptData, solver_name: str = "gurobi",
                                verbose: bool = True) -> dict:
    """
    Build and solve the extensive form of the stochastic flexible machine scheduling problem.

    Variables:
        x[j]         : capacity purchased for machine j  (continuous, >= 0)
        z[(i,j)]     : binary arc activation             (binary)
        y[(i,j), k]  : flow of job i through machine j in scenario k (continuous, >= 0)
        s[i, k]      : shortfall for job i in scenario k             (continuous, >= 0)

    Objective: minimize expected shortfall cost
        (1/S) * sum_{k,i} penalty[i] * s[i,k]

    Constraints:
        Budget:   sum_{(i,j)} fcost[i,j]*z[i,j] + sum_j cost[j]*x[j] <= budget
        yzrel:    y[i,j,k] <= (d[i,k] / rate[i,j]) * z[i,j]   for all arcs, scenarios
        capacity: sum_{i:(i,j) in arcs} y[i,j,k] <= x[j]       for all machines j, scenarios k
        demand:   s[i,k] + sum_{j:(i,j) in arcs} rate[i,j]*y[i,j,k] >= d[i,k]   for all jobs i, scenarios k
    """
    m = pe.ConcreteModel()

    machines  = list(range(data.n_machines))
    jobs      = list(range(data.n_jobs))
    scenarios = list(range(data.n_scenarios))
    arcs      = data.arcs

    # ── Variables ──────────────────────────────────────────────────────────────
    m.x = pe.Var(machines,                    domain=pe.NonNegativeReals)
    m.z = pe.Var(arcs,                        domain=pe.Binary)
    m.y = pe.Var(arcs, scenarios,             domain=pe.NonNegativeReals)
    m.s = pe.Var(jobs, scenarios,             domain=pe.NonNegativeReals)

    # ── Objective ──────────────────────────────────────────────────────────────
    prob = 1.0 / data.n_scenarios
    m.obj = pe.Objective(
        expr=prob * sum(
            data.penalties[i] * m.s[i, k]
            for i in jobs for k in scenarios
        ),
        sense=pe.minimize
    )

    # ── Budget constraint ──────────────────────────────────────────────────────
    m.budget_con = pe.Constraint(expr=(
        sum(data.fcosts[i, j] * m.z[i, j] for (i, j) in arcs)
        + sum(data.costs[j] * m.x[j] for j in machines)
        <= data.budget
    ))

    # ── yzrel: flow bounded by demand × arc activation ─────────────────────────
    # y[i,j,k] <= (d[i,k] / rate[i,j]) * z[i,j]
    # ⟺  rate[i,j] * y[i,j,k] - d[i,k] * z[i,j] <= 0
    # Since d[i,k] is data (constant) and z[i,j] is a variable, this is linear.
    def yzrel_rule(m, i, j, k):
        return (data.rates[(i, j)] * m.y[(i, j), k]
                <= data.dem_scens[(i, k)] * m.z[(i, j)])
    m.yzrel = pe.Constraint(arcs, scenarios, rule=yzrel_rule)

    # ── Machine capacity: sum of flows to machine j cannot exceed x[j] ─────────
    def capacity_rule(m, j, k):
        arcs_to_j = [(ii, jj) for (ii, jj) in arcs if jj == j]
        if not arcs_to_j:
            return pe.Constraint.Skip
        return sum(m.y[(ii, j), k] for (ii, _) in arcs_to_j) <= m.x[j]
    m.capacity = pe.Constraint(machines, scenarios, rule=capacity_rule)

    # ── Demand satisfaction ────────────────────────────────────────────────────
    def demand_rule(m, i, k):
        arcs_from_i = [(ii, jj) for (ii, jj) in arcs if ii == i]
        return (
            sum(data.rates[(i, jj)] * m.y[(i, jj), k] for (_, jj) in arcs_from_i)
            + m.s[i, k]
            >= data.dem_scens[(i, k)]
        )
    m.demand = pe.Constraint(jobs, scenarios, rule=demand_rule)

    # ── Solve ──────────────────────────────────────────────────────────────────
    solver = SolverFactory(solver_name)
    if solver_name == "gurobi":
        solver.options["OutputFlag"] = 1 if verbose else 0
        solver.options["TimeLimit"] = 600

    t0 = time.time()
    results = solver.solve(m, tee=verbose)
    elapsed = time.time() - t0

    obj_val = pe.value(m.obj)
    x_sol   = {j: pe.value(m.x[j]) for j in machines}
    z_sol   = {(i, j): pe.value(m.z[i, j]) for (i, j) in arcs}

    if verbose:
        print(f"\n{'='*60}")
        print(f"MONOLITHIC RESULT")
        print(f"  Objective value : {obj_val:.6f}")
        print(f"  Solve time      : {elapsed:.2f}s")
        print(f"  x (capacity)    : { {j: round(v,2) for j,v in x_sol.items() if v > 1e-4} }")
        print(f"  z (active arcs) : { [(i,j) for (i,j),v in z_sol.items() if v > 0.5] }")
        print(f"{'='*60}")

    return {
        "obj": obj_val,
        "x": x_sol,
        "z": z_sol,
        "elapsed": elapsed,
        "status": str(results.solver.termination_condition),
    }


if __name__ == "__main__":
    fname = sys.argv[1] if len(sys.argv) > 1 else "data/small_example.txt"
    data = readdata(fname)
    print(data.summary())
    build_and_solve_monolithic(data, verbose=True)
