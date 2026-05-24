"""
benders_classic.py — Classical Benders Branch-and-Cut for HW3.

Two-phase approach:
  Phase 1: LP relaxation (z continuous in [0,1]) → build up cut pool
  Phase 2: MIP with lazy Benders cuts via Gurobi callback

Must match monolithic.py objective value.

Usage:
    python benders_classic.py [data_file]
"""

import sys
import time
from typing import Dict, Tuple, Optional

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from data import readdata, OptData


# ──────────────────────────────────────────────────────────────────────────────
# Subproblem builder
# ──────────────────────────────────────────────────────────────────────────────

def build_subproblem(data: OptData, k: int) -> tuple:
    """
    Build a Gurobi LP subproblem for scenario k.

    Given fixed first-stage (x̄, z̄), the subproblem is:
        min  Σ_i penalty[i] * s[i]
        s.t. Σ_{i:(i,j)∈arcs} y[i,j]          <= x̄[j]              [capacity, dual π[j]]
             Σ_{j:(i,j)∈arcs} rate[i,j]*y[i,j] + s[i] >= d[i,k]    [demand,   dual λ[i]]
             y[i,j]                              <= (d[i,k]/rate[i,j])*z̄[i,j]  [yz, dual μ[i,j]]
             y, s >= 0

    The x̄, z̄ are passed via RHS when solving (not at build time).
    Returns: (model, x_cap_constrs, z_yz_constrs, s_vars, y_vars)
    """
    sub = gp.Model(f"sub_k{k}")
    sub.setParam("OutputFlag", 0)
    sub.setParam("Method", 1)      # dual simplex for LPs

    arcs = data.arcs
    jobs = range(data.n_jobs)
    machines = range(data.n_machines)

    # Variables
    y = sub.addVars(arcs, lb=0.0, name="y")
    s = sub.addVars(jobs, lb=0.0, name="s")

    # Objective
    sub.setObjective(
        gp.quicksum(data.penalties[i] * s[i] for i in jobs),
        GRB.MINIMIZE
    )

    # Capacity constraints — RHS = x̄[j] (updated per iteration)
    cap_constrs = {}
    for j in machines:
        arcs_to_j = [(i, jj) for (i, jj) in arcs if jj == j]
        if arcs_to_j:
            cap_constrs[j] = sub.addConstr(
                gp.quicksum(y[i, j] for (i, _) in arcs_to_j) <= 0.0,
                name=f"cap_{j}"
            )

    # Demand constraints — RHS = d[i,k] (fixed for this scenario)
    d_k = {i: data.dem_scens[(i, k)] for i in jobs}
    dem_constrs = {}
    for i in jobs:
        arcs_from_i = [(ii, jj) for (ii, jj) in arcs if ii == i]
        dem_constrs[i] = sub.addConstr(
            gp.quicksum(data.rates[(i, jj)] * y[(i, jj)] for (_, jj) in arcs_from_i)
            + s[i] >= d_k[i],
            name=f"dem_{i}"
        )

    # YZ constraints: y[i,j] <= (d[i,k]/rate[i,j]) * z̄[i,j]  → RHS updated per iteration
    yz_constrs = {}
    for (i, j) in arcs:
        rhs_coef = d_k[i] / data.rates[(i, j)]   # coefficient of z̄[i,j]
        yz_constrs[(i, j)] = sub.addConstr(
            y[(i, j)] <= 0.0,   # RHS = rhs_coef * z̄[i,j] — updated before solve
            name=f"yz_{i}_{j}"
        )

    sub.update()
    return sub, cap_constrs, yz_constrs, dem_constrs, y, s, d_k


def solve_subproblem(sub, cap_constrs, yz_constrs, dem_constrs, d_k,
                     x_bar: dict, z_bar: dict, data: OptData) -> tuple:
    """
    Update RHS and solve the subproblem. Returns (Q_k, pi, mu) or None on failure.
      Q_k  : optimal subproblem objective
      pi   : {j: dual of capacity constraint for machine j}
      mu   : {(i,j): dual of yz constraint for arc (i,j)}
    """
    # Update capacity RHS: Σ y[i,j] <= x̄[j]
    for j, con in cap_constrs.items():
        con.RHS = float(x_bar[j])

    # Update YZ RHS: y[i,j] <= (d[i,k]/rate[i,j]) * z̄[i,j]
    for (i, j), con in yz_constrs.items():
        con.RHS = float(d_k[i] / data.rates[(i, j)] * z_bar[(i, j)])

    sub.optimize()

    if sub.Status != GRB.OPTIMAL:
        return None, None, None

    Q_k = sub.ObjVal

    # Capacity duals π[j] (constraint: Σ y <= x̄[j], so dual ≤ 0 in min problem)
    pi = {j: cap_constrs[j].Pi for j in cap_constrs}

    # YZ duals μ[i,j]
    mu = {(i, j): yz_constrs[(i, j)].Pi for (i, j) in yz_constrs}

    return Q_k, pi, mu


# ──────────────────────────────────────────────────────────────────────────────
# Master builder
# ──────────────────────────────────────────────────────────────────────────────

def build_master(data: OptData, lp_relaxation: bool = False) -> tuple:
    """Build the master problem with η[k] for each scenario."""
    master = gp.Model("master")
    master.setParam("OutputFlag", 0)

    machines  = range(data.n_machines)
    arcs      = data.arcs
    scenarios = range(data.n_scenarios)

    vtype_z = GRB.CONTINUOUS if lp_relaxation else GRB.BINARY
    x   = master.addVars(machines, lb=0.0, name="x")
    z   = master.addVars(arcs, lb=0.0, ub=1.0, vtype=vtype_z, name="z")
    eta = master.addVars(scenarios, lb=0.0, name="eta")

    # Budget
    master.addConstr(
        gp.quicksum(data.fcosts[(i, j)] * z[(i, j)] for (i, j) in arcs)
        + gp.quicksum(data.costs[j] * x[j] for j in machines)
        <= data.budget,
        name="budget"
    )

    # Objective
    prob = 1.0 / data.n_scenarios
    master.setObjective(
        prob * gp.quicksum(eta[k] for k in scenarios),
        GRB.MINIMIZE
    )

    master.update()
    return master, x, z, eta


# ──────────────────────────────────────────────────────────────────────────────
# Cut adder
# ──────────────────────────────────────────────────────────────────────────────

def add_optimality_cut(master, x, z, eta, k, Q_k, pi, mu,
                       x_bar, z_bar, data: OptData, callback=False, cb_data=None):
    """
    Add Benders optimality cut for scenario k:
        η[k] >= Q_k + Σ_j π[j]*(x[j]-x̄[j]) + Σ_{(i,j)} (d_k/r_ij)*μ[i,j]*(z[i,j]-z̄[i,j])

    The sensitivity of Q_k w.r.t. z[i,j] is (d[i,k]/rate[i,j]) * μ[i,j]
    because the RHS of the yz constraint = (d_k/r)*z.
    """
    machines = range(data.n_machines)
    arcs     = data.arcs
    d_k      = {i: data.dem_scens[(i, k)] for i in range(data.n_jobs)}

    cut_rhs = (
        Q_k
        + gp.quicksum(pi.get(j, 0.0) * (x[j] - x_bar[j]) for j in machines)
        + gp.quicksum(
            (d_k[i] / data.rates[(i, j)]) * mu.get((i, j), 0.0) * (z[(i, j)] - z_bar[(i, j)])
            for (i, j) in arcs
        )
    )

    if callback:
        master.cbLazy(eta[k] >= cut_rhs)
    else:
        master.addConstr(eta[k] >= cut_rhs, name=f"benders_k{k}")


# ──────────────────────────────────────────────────────────────────────────────
# Main Benders loop
# ──────────────────────────────────────────────────────────────────────────────

def run_classical_benders(data: OptData, verbose: bool = True,
                          max_lp_iters: int = 200) -> dict:
    """
    Run classical Benders B&C:
      Phase 1 — LP relaxation loop until no violated cuts
      Phase 2 — MIP with Gurobi lazy constraint callback
    """
    t_start = time.time()
    scenarios = range(data.n_scenarios)

    # ── Build subproblems (one per scenario, reused across iterations) ─────────
    sub_data = {}
    for k in scenarios:
        sub_data[k] = build_subproblem(data, k)

    # ── Phase 1: LP relaxation ────────────────────────────────────────────────
    if verbose:
        print("\n--- Phase 1: Benders on LP relaxation ---")

    master, x, z, eta = build_master(data, lp_relaxation=True)
    master.setParam("Method", 2)   # barrier for LP

    total_lp_cuts = 0
    for lp_iter in range(1, max_lp_iters + 1):
        master.optimize()
        if master.Status != GRB.OPTIMAL:
            print(f"  LP master not optimal (status {master.Status}), stopping LP phase.")
            break

        x_bar = {j: master.getVarByName(f"x[{j}]").X for j in range(data.n_machines)}
        z_bar = {(i, j): master.getVarByName(f"z[{i},{j}]").X for (i, j) in data.arcs}
        eta_bar = {k: master.getVarByName(f"eta[{k}]").X for k in scenarios}

        cuts_added = 0
        for k in scenarios:
            sub, cap_c, yz_c, dem_c, y_v, s_v, d_k = sub_data[k]
            Q_k, pi, mu = solve_subproblem(sub, cap_c, yz_c, dem_c, d_k, x_bar, z_bar, data)
            if Q_k is None:
                continue
            if eta_bar[k] < Q_k - 1e-6:
                add_optimality_cut(master, x, z, eta, k, Q_k, pi, mu, x_bar, z_bar, data)
                cuts_added += 1

        total_lp_cuts += cuts_added
        if verbose:
            print(f"  LP iter {lp_iter}: obj={master.ObjVal:.4f}, cuts={cuts_added}")
        if cuts_added == 0:
            if verbose:
                print(f"  LP phase converged ({total_lp_cuts} total cuts).")
            break

    # ── Phase 2: MIP with lazy cuts callback ──────────────────────────────────
    if verbose:
        print("\n--- Phase 2: Benders Branch-and-Cut (MIP) ---")

    # Convert z to binary in the same model
    for (i, j) in data.arcs:
        master.getVarByName(f"z[{i},{j}]").VType = GRB.BINARY
    master.update()
    master.setParam("LazyConstraints", 1)
    master.setParam("OutputFlag", 1 if verbose else 0)
    master.setParam("Method", -1)
    master.setParam("TimeLimit", 600)

    # Attach data for callback
    master._sub_data  = sub_data
    master._x         = x
    master._z         = z
    master._eta       = eta
    master._data      = data
    master._scenarios = list(scenarios)

    def benders_callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return
        x_cb  = {j: model.cbGetSolution(model._x[j]) for j in range(model._data.n_machines)}
        z_cb  = {(i, j): model.cbGetSolution(model._z[(i, j)]) for (i, j) in model._data.arcs}
        eta_cb = {k: model.cbGetSolution(model._eta[k]) for k in model._scenarios}

        for k in model._scenarios:
            sub, cap_c, yz_c, dem_c, y_v, s_v, d_k = model._sub_data[k]
            Q_k, pi, mu = solve_subproblem(sub, cap_c, yz_c, dem_c, d_k, x_cb, z_cb, model._data)
            if Q_k is None:
                continue
            if eta_cb[k] < Q_k - 1e-6:
                add_optimality_cut(model, model._x, model._z, model._eta,
                                   k, Q_k, pi, mu, x_cb, z_cb, model._data,
                                   callback=True)

    master.optimize(benders_callback)

    elapsed = time.time() - t_start

    obj_val = master.ObjVal if master.SolCount > 0 else float("nan")
    x_sol   = {j: x[j].X for j in range(data.n_machines)} if master.SolCount > 0 else {}
    z_sol   = {(i, j): z[(i, j)].X for (i, j) in data.arcs} if master.SolCount > 0 else {}

    if verbose:
        print(f"\n{'='*60}")
        print(f"CLASSICAL BENDERS RESULT")
        print(f"  Objective value : {obj_val:.6f}")
        print(f"  LP cuts added   : {total_lp_cuts}")
        print(f"  Solve time      : {elapsed:.2f}s")
        print(f"  x (capacity)    : { {j: round(v, 2) for j,v in x_sol.items() if v > 1e-4} }")
        print(f"  z (active arcs) : { [(i,j) for (i,j),v in z_sol.items() if v > 0.5] }")
        print(f"{'='*60}")

    return {
        "obj": obj_val,
        "x": x_sol,
        "z": z_sol,
        "elapsed": elapsed,
        "lp_cuts": total_lp_cuts,
        "status": master.Status,
    }


if __name__ == "__main__":
    fname = sys.argv[1] if len(sys.argv) > 1 else "data/small_example.txt"
    data = readdata(fname)
    print(data.summary())
    run_classical_benders(data, verbose=True)
