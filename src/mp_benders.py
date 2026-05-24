"""
mp_benders.py — MP-on-the-Fly Benders Decomposition for HW3.

Implements the framework from:
  "Benders Decomposition Using Graph Modeling and Multi-Parametric Programming"

Key idea: Replace LP subproblem solves with multiparametric (MP) function evaluations.
  - Build ONE MP-LP subproblem using MPModeler where θ = (x[j], z[i,j], d[i]).
  - On each Benders B&C iteration, query the MP solution at the current θ point.
  - If the critical region (CR) for that θ is already cached, use it directly (O(1) eval).
  - Otherwise, solve at θ, generate the CR, and cache it.
  - The MP dual function λ(θ) = Cθ + d gives Benders cut coefficients via -F[AS]^T @ lm.

MP Subproblem structure (LP, parametric in θ):
    min  Σ_i penalty[i] * s[i]
    s.t. Σ_{i:(i,m)∈arcs} y[i,m] <= x_param[m]         [capacity]
         Σ_{j:(i,j)∈arcs} rate*y[i,j] + s[i] >= d_param[i]  [demand]
         rate[i,j] * y[i,j] <= d_param[i]               [yz-rate]
         y[i,j] <= M_ij * z_param[i,j]                  [yz-z  ]
         y, s >= 0

The last two constraints together are equivalent to y[i,j] <= (d/r)*z at integer z,
and a valid relaxation at fractional z (conservative: allows more flow than original).

Parameter vector θ ordering:
    θ[0 : n_m]               = x[j]    for j in 0..n_m-1
    θ[n_m : n_m+n_a]         = z[i,j]  for (i,j) in sorted_arcs
    θ[n_m+n_a : n_m+n_a+n_j] = d[i]    for i in 0..n_j-1

Benders cut gradient (from paper eq 14):
    ∂J*/∂θ = F^T @ μ_LP
    where μ_LP = -CR.lagrange_multipliers(θ) (PPOPT uses positive magnitudes)

LP relaxation phase is SKIPPED because the yz relaxation makes MP subproblem inexact
for fractional z, breaking the LP lower-bounding property of Benders. The MIP phase
uses integer z always, where the MP subproblem is exact.

Usage:
    python mp_benders.py [data_file]
    python mp_benders.py data/small_example.txt
"""

import sys
import os
import time
import pickle
from typing import Optional, List, Dict, Tuple

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from ppopt.mpmodel import MPModeler
from ppopt.solution import Solution
from ppopt.utils.mpqp_utils import gen_cr_from_active_set
from ppopt.critical_region import CriticalRegion

from data import readdata, OptData


# ──────────────────────────────────────────────────────────────────────────────
# Build the MP subproblem (once, shared across all scenarios and iterations)
# ──────────────────────────────────────────────────────────────────────────────

def build_mp_subproblem(data: OptData):
    """
    Formulate the parametric LP subproblem using PPOPT's MPModeler.

    θ = (x_params, z_params, d_params)  — first-stage decisions + uncertainty.
    One shared MP program serves ALL scenarios (scenario demand d[i,k] varies θ).

    Returns:
        prog        : MPLP_Program
        sorted_arcs : canonical arc ordering for z_param indexing
        theta_meta  : dict with index slices for each parameter group
    """
    n_m = data.n_machines
    n_j = data.n_jobs
    sorted_arcs = data.arcs        # already sorted from readdata()
    n_a = len(sorted_arcs)
    arc_to_idx = {arc: idx for idx, arc in enumerate(sorted_arcs)}

    model = MPModeler()

    # ── Decision variables ────────────────────────────────────────────────────
    y_vars = {(i, j): model.add_var(name=f"y_{i}_{j}") for (i, j) in sorted_arcs}
    s_vars = {i: model.add_var(name=f"s_{i}") for i in range(n_j)}

    # ── Parameters θ (ORDERING MATTERS — determines F matrix columns) ─────────
    # Group 1: x_params   → θ[0 : n_m]
    x_params = {j: model.add_param(name=f"x_{j}") for j in range(n_m)}
    # Group 2: v_params   → θ[n_m : n_m + n_a] (replaces z_params, directly limits capacity)
    v_params = {(i, j): model.add_param(name=f"v_{i}_{j}") for (i, j) in sorted_arcs}
    # Group 3: d_params   → θ[n_m + n_a : n_m + n_a + n_j]
    d_params = {i: model.add_param(name=f"d_{i}") for i in range(n_j)}

    # ── Constraints ───────────────────────────────────────────────────────────
    # 1. Capacity: Σ_{i:(i,m)∈arcs} y[i,m] <= x_param[m]
    for m in range(n_m):
        arcs_to_m = [(i, j) for (i, j) in sorted_arcs if j == m]
        if arcs_to_m:
            model.add_constr(
                sum(y_vars[(i, m)] for (i, _) in arcs_to_m) <= x_params[m]
            )

    # 2. Demand: Σ_{j:(i,j)∈arcs} rate*y[i,j] + s[i] >= d_param[i]
    for i in range(n_j):
        arcs_from_i = [(ii, jj) for (ii, jj) in sorted_arcs if ii == i]
        model.add_constr(
            sum(data.rates[(i, jj)] * y_vars[(i, jj)] for (_, jj) in arcs_from_i)
            + s_vars[i]
            >= d_params[i]
        )

    # 3. YZ-rate: rate * y_ij <= d_i
    # REMOVED: This is perfectly implied by YZ-v because v_ij = (d_i/rate)*z.
    # Having both causes severe numerical degeneracy in the MP-LP offline solver.
    # for (i, j) in sorted_arcs:
    #     model.add_constr(data.rates[(i, j)] * y_vars[(i, j)] <= d_params[i])

    # 4. YZ-v: y[i,j] <= v_param[i,j]   (where v_param corresponds to (d_i/a_ij)*z)
    for (i, j) in sorted_arcs:
        model.add_constr(y_vars[(i, j)] <= v_params[(i, j)])

    # 5. Non-negativity
    for (i, j) in sorted_arcs:
        model.add_constr(y_vars[(i, j)] >= 0)
    for i in range(n_j):
        model.add_constr(s_vars[i] >= 0)

    # ── Parameter bounds (Θ polytope) ─────────────────────────────────────────
    x_ub = data.budget / min(data.costs.values()) if data.costs else 1e6
    for j in range(n_m):
        model.add_constr(x_params[j] >= 0)
        model.add_constr(x_params[j] <= x_ub)

    for (i, j) in sorted_arcs:
        model.add_constr(v_params[(i, j)] >= 0)
        model.add_constr(v_params[(i, j)] <= data.d_max / data.rates[(i, j)])

    d_max = data.d_max
    d_min = data.d_min
    for i in range(n_j):
        model.add_constr(d_params[i] >= d_min)
        model.add_constr(d_params[i] <= d_max)

    # ── Objective ─────────────────────────────────────────────────────────────
    model.set_objective(sum(data.penalties[i] * s_vars[i] for i in range(n_j)))

    # ── Formulate and process ─────────────────────────────────────────────────
    prog = model.formulate_problem()
    prog.process_constraints()

    theta_meta = {
        "n_x":        n_m,
        "n_v":        n_a,
        "n_d":        n_j,
        "x_slice":    slice(0, n_m),
        "v_slice":    slice(n_m, n_m + n_a),
        "d_slice":    slice(n_m + n_a, n_m + n_a + n_j),
        "arc_to_idx": arc_to_idx,
    }

    print(f"  MP program: {prog.num_x()} decision vars, "
          f"{prog.num_constraints()} constraints, {prog.num_t()} parameters")

    return prog, sorted_arcs, theta_meta


# ──────────────────────────────────────────────────────────────────────────────
# Theta vector construction
# ──────────────────────────────────────────────────────────────────────────────

def build_theta(x_bar: dict, v_bar: dict, d_k: dict,
                sorted_arcs: list, meta: dict) -> np.ndarray:
    """
    Assemble the θ column vector (shape (n_params, 1)).
    Ordering: [x_bar..., v_bar (in sorted_arcs order), d_k...]
    """
    n_x = meta["n_x"]
    n_v = meta["n_v"]
    n_d = meta["n_d"]
    arc_to_idx = meta["arc_to_idx"]

    theta = np.zeros((n_x + n_v + n_d, 1))
    for j in range(n_x):
        theta[j, 0] = float(x_bar[j])
    for (i, j) in sorted_arcs:
        theta[n_x + arc_to_idx[(i, j)], 0] = float(v_bar[(i, j)])
    for i in range(n_d):
        theta[n_x + n_v + i, 0] = float(d_k[i])

    return theta


# ──────────────────────────────────────────────────────────────────────────────
# Offline CR lookup
# ──────────────────────────────────────────────────────────────────────────────

def get_or_compute_cr(mp_sol: Solution, prog,
                      theta: np.ndarray) -> Optional[CriticalRegion]:
    """
    Look up θ in the precomputed offline CR cache.
    """
    CR = mp_sol.get_region_no_overlap(theta)
    if CR is not None:
        return CR

    return None


# ──────────────────────────────────────────────────────────────────────────────
# Benders cut from MP critical region
# ──────────────────────────────────────────────────────────────────────────────

def get_mp_benders_cut(CR: CriticalRegion, theta: np.ndarray,
                       prog, meta: dict, sorted_arcs: list) -> tuple:
    """
    Extract Benders cut from the MP critical region.

    The cut is η[k] >= J*(θ̄) + (∂J*/∂θ)^T (θ - θ̄)
    where ∂J*/∂θ = F^T @ μ_LP.

    We use the exact LP duals cached on the CR during generation instead of
    PPOPT's CR.lagrange_multipliers(θ) to avoid constraint scaling issues.

    Returns:
        Q_k    : float — optimal subproblem cost at θ̄
        grad_x : {j: ∂J*/∂x[j]}         (≤ 0: more capacity → less cost)
        grad_v : {(i,j): ∂J*/∂v[i,j]}   (≤ 0: more capacity → less cost)
    """
    x_star = CR.evaluate(theta)                     # shape (n_vars, 1)
    Q_k = float((prog.c.T @ x_star).item())

    # Use PPOPT's lagrange multipliers directly as requested
    lm_cr = np.array(CR.lagrange_multipliers(theta)).flatten()
    active_set = list(CR.active_set)
    F_active = prog.F[active_set, :]
    
    # ∂J*/∂θ = -F^T @ lm  (since PPOPT returns positive magnitudes)
    grad_theta = -(F_active.T @ lm_cr)              # shape (n_params,)

    n_x = meta["n_x"]
    arc_to_idx = meta["arc_to_idx"]

    grad_x = {j: float(grad_theta[j]) for j in range(n_x)}
    grad_v = {(i, j): float(grad_theta[n_x + arc_to_idx[(i, j)]])
              for (i, j) in sorted_arcs}

    return Q_k, grad_x, grad_v


# ──────────────────────────────────────────────────────────────────────────────
# Master problem
# ──────────────────────────────────────────────────────────────────────────────

def build_master(data: OptData, lp_relaxation: bool = False) -> tuple:
    """Build the Gurobi master problem (x, z, η)."""
    master = gp.Model("master_mp")
    master.setParam("OutputFlag", 0)

    machines  = range(data.n_machines)
    arcs      = data.arcs
    scenarios = range(data.n_scenarios)

    vtype_z = GRB.CONTINUOUS if lp_relaxation else GRB.BINARY
    x   = master.addVars(machines, lb=0.0, name="x")
    z   = master.addVars(arcs, lb=0.0, ub=1.0, vtype=vtype_z, name="z")
    eta = master.addVars(scenarios, lb=0.0, name="eta")

    master.addConstr(
        gp.quicksum(data.fcosts[(i, j)] * z[(i, j)] for (i, j) in arcs)
        + gp.quicksum(data.costs[j] * x[j] for j in machines)
        <= data.budget,
        name="budget"
    )

    prob = 1.0 / data.n_scenarios
    master.setObjective(
        prob * gp.quicksum(eta[k] for k in scenarios),
        GRB.MINIMIZE
    )
    master.update()
    return master, x, z, eta


def add_mp_cut(master, x, z, eta, k: int, Q_k: float,
               grad_x: dict, grad_v: dict,
               x_bar: dict, v_bar: dict, data: OptData,
               callback: bool = False):
    """Add Benders cut mapping v bounds back to z variables"""
    v_expr = {(i, j): z[(i, j)] * (data.dem_scens[(i, k)] / data.rates[(i, j)]) for (i, j) in data.arcs}
    
    cut_rhs = (
        Q_k
        + gp.quicksum(grad_x[j] * (x[j] - x_bar[j]) for j in range(data.n_machines))
        + gp.quicksum(grad_v[(i, j)] * (v_expr[(i, j)] - v_bar[(i, j)])
                      for (i, j) in data.arcs)
    )
    if callback:
        master.cbLazy(eta[k] >= cut_rhs)
    else:
        master.addConstr(eta[k] >= cut_rhs, name=f"mp_cut_k{k}")


# ──────────────────────────────────────────────────────────────────────────────
# Main MP-Benders B&C
# ──────────────────────────────────────────────────────────────────────────────

def run_mp_benders(data: OptData, fname: str, verbose: bool = True) -> dict:
    """
    MP Benders Branch-and-Cut (Offline) with LP Relaxation Phase 1.
    """
    t_start = time.time()
    scenarios = list(range(data.n_scenarios))

    # ── Build the MP subproblem ───────────────────────────────────────────────
    if verbose:
        print("\n--- Building MP subproblem ---")
    t_mp = time.time()
    prog, sorted_arcs, meta = build_mp_subproblem(data)
    if verbose:
        print(f"  MP build time: {time.time() - t_mp:.2f}s")

    # ── Offline MP Solve (with caching) ───────────────────────────────────────
    cache_file = fname.replace('.txt', '_mp_sol.pkl')
    if os.path.exists(cache_file):
        if verbose:
            print(f"\n--- Loading MP subproblem from cache: {cache_file} ---")
        with open(cache_file, 'rb') as f:
            mp_sol = pickle.load(f)
        if verbose:
            print(f"  Loaded {len(mp_sol.critical_regions)} CRs.")
    else:
        if verbose:
            print("\n--- Solving MP subproblem offline (finding all CRs) ---")
        t_offline = time.time()
        from ppopt.mp_solvers.solve_mpqp import solve_mpqp, mpqp_algorithm
        
        mp_sol = solve_mpqp(prog, algorithm=mpqp_algorithm.geometric_parallel_exp)
        if mp_sol is None:
            print("  WARNING: Offline solve failed.")
            mp_sol = Solution(prog, [])
        else:
            print(f"  Offline solve finished in {time.time() - t_offline:.2f}s. "
                  f"Found {len(mp_sol.critical_regions)} CRs.")
            with open(cache_file, 'wb') as f:
                pickle.dump(mp_sol, f)
            print(f"  Saved MP solution to cache.")

    # ── Phase 1: MP-Benders on LP relaxation ──────────────────────────────────
    if verbose:
        print("\n--- Phase 1: MP-Benders on LP relaxation ---")

    master, x, z, eta = build_master(data, lp_relaxation=True)
    master.setParam("OutputFlag", 0)

    lp_iter = 1
    total_lp_cuts = 0
    while True:
        master.optimize()
        
        x_val = {j: x[j].X for j in range(data.n_machines)}
        z_val = {arc: z[arc].X for arc in data.arcs}
        eta_val = {k: eta[k].X for k in scenarios}

        cuts_added = 0
        for k in scenarios:
            d_k = {i: data.dem_scens[(i, k)] for i in range(data.n_jobs)}
            v_val = {(i, j): z_val[(i, j)] * (d_k[i] / data.rates[(i, j)]) for (i, j) in sorted_arcs}
            
            theta = build_theta(x_val, v_val, d_k, sorted_arcs, meta)
            CR = get_or_compute_cr(mp_sol, prog, theta)
            if CR is None:
                continue
                
            Q_k, grad_x, grad_v = get_mp_benders_cut(CR, theta, prog, meta, sorted_arcs)
            
            if eta_val[k] < Q_k - 1e-4:
                add_mp_cut(master, x, z, eta, k, Q_k, grad_x, grad_v, x_val, v_val, data, callback=False)
                cuts_added += 1
                
        if verbose:
            print(f"  LP iter {lp_iter}: obj={master.ObjVal:.4f}, cuts={cuts_added}")
            
        if cuts_added == 0:
            break
            
        total_lp_cuts += cuts_added
        lp_iter += 1

    if verbose:
        print(f"  LP phase converged ({total_lp_cuts} total cuts).")

    # Convert z to binary for Phase 2
    for arc in data.arcs:
        z[arc].VType = GRB.BINARY
    master.update()

    # ── Phase 2: MIP B&C with lazy MP cuts ────────────────────────────────────
    if verbose:
        print("\n--- Phase 2: MP-Benders Branch-and-Cut (MIP) ---")

    master.setParam("LazyConstraints", 1)
    master.setParam("OutputFlag", 1 if verbose else 0)
    master.setParam("TimeLimit", 600)

    # Attach shared state for callback
    master._mp_sol      = mp_sol
    master._prog        = prog
    master._sorted_arcs = sorted_arcs
    master._meta        = meta
    master._x           = x
    master._z           = z
    master._eta         = eta
    master._data        = data
    master._scenarios   = scenarios

    mip_cr_new  = [0]
    mip_cr_hits = [0]
    mip_cuts    = [0]

    def mp_benders_callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return

        x_cb   = {j: model.cbGetSolution(model._x[j])
                  for j in range(model._data.n_machines)}
        z_cb   = {arc: model.cbGetSolution(model._z[arc])
                  for arc in model._data.arcs}
        eta_cb = {k: model.cbGetSolution(model._eta[k])
                  for k in model._scenarios}

        for k in model._scenarios:
            d_k = {i: model._data.dem_scens[(i, k)]
                   for i in range(model._data.n_jobs)}
            v_cb = {(i, j): z_cb[(i, j)] * (d_k[i] / model._data.rates[(i, j)])
                    for (i, j) in model._sorted_arcs}
                    
            theta = build_theta(x_cb, v_cb, d_k,
                                model._sorted_arcs, model._meta)

            n_before = len(model._mp_sol.critical_regions)
            CR = get_or_compute_cr(model._mp_sol, model._prog, theta)
            n_after  = len(model._mp_sol.critical_regions)

            if CR is None:
                continue

            if n_after > n_before:
                mip_cr_new[0] += 1
            else:
                mip_cr_hits[0] += 1

            Q_k, grad_x, grad_v = get_mp_benders_cut(
                CR, theta, model._prog, model._meta, model._sorted_arcs
            )

            if eta_cb[k] < Q_k - 1e-6:
                add_mp_cut(model, model._x, model._z, model._eta,
                           k, Q_k, grad_x, grad_v, x_cb, v_cb, model._data,
                           callback=True)
                mip_cuts[0] += 1

    master.optimize(mp_benders_callback)

    elapsed   = time.time() - t_start
    obj_val   = master.ObjVal if master.SolCount > 0 else float("nan")
    x_sol     = {j: x[j].X for j in range(data.n_machines)} if master.SolCount > 0 else {}
    z_sol     = {arc: z[arc].X for arc in data.arcs}          if master.SolCount > 0 else {}
    total_crs = len(mp_sol.critical_regions)

    if verbose:
        print(f"\n{'='*60}")
        print(f"MP-BENDERS RESULT")
        print(f"  Objective value   : {obj_val:.6f}")
        print(f"  Lazy cuts added   : {mip_cuts[0]}")
        print(f"  Total CRs cached  : {total_crs}")
        print(f"  CRs generated     : {mip_cr_new[0]}")
        print(f"  Cache hits        : {mip_cr_hits[0]}")
        print(f"  Solve time        : {elapsed:.2f}s")
        print(f"  x (capacity)      : { {j: round(v, 2) for j,v in x_sol.items() if v > 1e-4} }")
        print(f"  z (active arcs)   : { [arc for arc,v in z_sol.items() if v > 0.5] }")
        print(f"{'='*60}")

    return {
        "obj":        obj_val,
        "x":          x_sol,
        "z":          z_sol,
        "elapsed":    elapsed,
        "total_crs":  total_crs,
        "mip_cuts":   mip_cuts[0],
        "status":     master.Status,
    }


if __name__ == "__main__":
    fname = sys.argv[1] if len(sys.argv) > 1 else "data/small_example.txt"
    data = readdata(fname)
    print(data.summary())
    run_mp_benders(data, fname, verbose=True)
