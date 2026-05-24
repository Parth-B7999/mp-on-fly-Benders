"""
mp_benders_on_the_fly.py — Custom MP-on-the-Fly Benders Decomposition for HW3.

Implements a purely Gurobi-based Multi-Parametric (MP) Cacher, completely 
bypassing the PPOPT library to achieve high scalability.
"""

import sys
import os
import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from concurrent.futures import ThreadPoolExecutor

from data import readdata, OptData
from simple_mp_cacher import SimpleMPCacher


# ──────────────────────────────────────────────────────────────────────────────
# 1. MP Subproblem Builder (Generic Gurobi LP)
# ──────────────────────────────────────────────────────────────────────────────

def build_mp_subproblem(data: OptData) -> tuple:
    """
    Build a generic Gurobi model for the subproblem, extract matrices, 
    and initialize the SimpleMPCacher.
    """
    arcs = data.arcs
    jobs = range(data.n_jobs)
    machines = range(data.n_machines)

    sub = gp.Model("generic_sub")
    sub.setParam("OutputFlag", 0)
    sub.setParam("Method", 1) # Dual simplex

    y = sub.addVars(arcs, lb=0.0, name="y")
    s = sub.addVars(jobs, lb=0.0, name="s")

    sub.setObjective(
        gp.quicksum(data.penalties[i] * s[i] for i in jobs),
        GRB.MINIMIZE
    )

    cap_order = []
    cap_constrs = {}
    for j in machines:
        arcs_to_j = [(i, jj) for (i, jj) in arcs if jj == j]
        if arcs_to_j:
            cap_constrs[j] = sub.addConstr(
                gp.quicksum(y[i, j] for (i, _) in arcs_to_j) <= 0.0,
                name=f"cap_{j}"
            )
            cap_order.append(j)

    dem_order = []
    dem_constrs = {}
    for i in jobs:
        arcs_from_i = [(ii, jj) for (ii, jj) in arcs if ii == i]
        dem_constrs[i] = sub.addConstr(
            gp.quicksum(data.rates[(i, jj)] * y[(i, jj)] for (_, jj) in arcs_from_i) + s[i] >= 0.0,
            name=f"dem_{i}"
        )
        dem_order.append(i)

    yz_order = []
    yz_constrs = {}
    for (i, j) in arcs:
        yz_constrs[(i, j)] = sub.addConstr(
            y[(i, j)] <= 0.0,
            name=f"yz_{i}_{j}"
        )
        yz_order.append((i, j))

    sub.update()

    A = sub.getA()
    c = [v.Obj for v in sub.getVars()]
    sense = [c_obj.Sense for c_obj in sub.getConstrs()]

    cacher = SimpleMPCacher(A, c, sense)

    meta = {
        'cap_order': cap_order,
        'dem_order': dem_order,
        'yz_order': yz_order,
        'sub_model': sub,
        'sub_constrs': sub.getConstrs()
    }
    return cacher, meta

def build_theta(x_bar: dict, z_bar: dict, d_k: dict, data: OptData, meta: dict) -> np.ndarray:
    """Build the RHS vector (theta) matching the exact constraint order."""
    theta = []
    for j in meta['cap_order']:
        theta.append(x_bar[j])
    for i in meta['dem_order']:
        theta.append(d_k[i])
    for (i, j) in meta['yz_order']:
        rhs_coef = d_k[i] / data.rates[(i, j)]
        theta.append(rhs_coef * z_bar[(i, j)])
    return np.array(theta)

def get_or_compute_duals(cacher: SimpleMPCacher, theta: np.ndarray, meta: dict) -> tuple:
    """
    Look up theta in the custom MP cache.
    If not found, use Gurobi to extract the optimal basis and cache it.
    """
    pi = cacher.evaluate(theta)
    if pi is not None:
        return pi, True

    sub = meta['sub_model']
    constrs = meta['sub_constrs']
    
    for idx, c_obj in enumerate(constrs):
        c_obj.RHS = theta[idx]
        
    sub.optimize()
    if sub.Status != GRB.OPTIMAL:
        return None, False

    v_basis = [v.VBasis for v in sub.getVars()]
    c_basis = [c_obj.CBasis for c_obj in constrs]
    
    cacher.add_basis(v_basis, c_basis)
    
    pi = np.array([c_obj.Pi for c_obj in constrs])
    return pi, False


# ──────────────────────────────────────────────────────────────────────────────
# 2. Master Problem & Benders Cut
# ──────────────────────────────────────────────────────────────────────────────

def build_master(data: OptData, lp_relaxation: bool = False) -> tuple:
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
               pi_cap: dict, pi_dem: dict, pi_yz: dict,
               d_k: dict, data: OptData, meta: dict, callback: bool = False):
    """
    Add the exact analytical Benders cut from the dual multipliers.
    Q(x, z) = sum_j (pi_cap * x) + sum_i (pi_dem * d) + sum_ij (pi_yz * (d/r)*z)
    """
    cut_rhs = 0.0
    
    if meta['cap_order']:
        cut_rhs += gp.quicksum(pi_cap[j] * x[j] for j in meta['cap_order'])
        
    if meta['dem_order']:
        cut_rhs += gp.quicksum(pi_dem[i] * d_k[i] for i in meta['dem_order'])
        
    if meta['yz_order']:
        cut_rhs += gp.quicksum(pi_yz[(i, j)] * (d_k[i] / data.rates[(i, j)]) * z[(i, j)] 
                               for (i, j) in meta['yz_order'])
                               
    if callback:
        master.cbLazy(eta[k] >= cut_rhs)
    else:
        master.addConstr(eta[k] >= cut_rhs, name=f"mp_cut_k{k}")


# ──────────────────────────────────────────────────────────────────────────────
# 3. Main MP-Benders Loop
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_scenario(k, x_val, z_val, cacher, meta, data):
    """
    Independent worker function for evaluating a scenario. 
    Thread-safe because `cacher` and its `sub_model` are unique per scenario.
    """
    d_k = {i: data.dem_scens[(i, k)] for i in range(data.n_jobs)}
    theta = build_theta(x_val, z_val, d_k, data, meta)
    pi, is_hit = get_or_compute_duals(cacher, theta, meta)
    
    if pi is None:
        return k, False, None, None, None, None, d_k

    n_cap = len(meta['cap_order'])
    n_dem = len(meta['dem_order'])
    
    pi_cap = {j: pi[idx] for idx, j in enumerate(meta['cap_order'])}
    pi_dem = {i: pi[n_cap + idx] for idx, i in enumerate(meta['dem_order'])}
    pi_yz  = {(i, j): pi[n_cap + n_dem + idx] for idx, (i, j) in enumerate(meta['yz_order'])}

    Q_k = float(np.dot(pi, theta))
    return k, is_hit, Q_k, pi_cap, pi_dem, pi_yz, d_k

def run_mp_benders(data: OptData, verbose: bool = True) -> dict:
    t_start = time.time()
    scenarios = list(range(data.n_scenarios))

    if verbose:
        print("\n--- Building MP subproblems (one cacher per scenario) ---")
        
    cachers = []
    cacher_metas = []
    for k in scenarios:
        cacher, meta = build_mp_subproblem(data)
        cachers.append(cacher)
        cacher_metas.append(meta)

    # ── Phase 1: MP-Benders on LP relaxation ──────────────────────────────────
    if verbose:
        print("\n--- Phase 1: MP-Benders on LP relaxation ---")

    master, x, z, eta = build_master(data, lp_relaxation=True)
    master.setParam("OutputFlag", 0)

    lp_iter = 1
    total_lp_cuts = 0
    max_workers = 8  # Limit workers to avoid oversubscribing physical cores
    
    while True:
        master.optimize()
        
        x_val = {j: x[j].X for j in range(data.n_machines)}
        z_val = {arc: z[arc].X for arc in data.arcs}
        eta_val = {k: eta[k].X for k in scenarios}

        cuts_added = 0
        
        # Parallel Evaluation
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(evaluate_scenario, k, x_val, z_val, cachers[k], cacher_metas[k], data)
                for k in scenarios
            ]
            
            # Sequential Cut Injection
            for future in futures:
                k, is_hit, Q_k, pi_cap, pi_dem, pi_yz, d_k = future.result()
                
                if Q_k is None:
                    continue
                    
                if eta_val[k] < Q_k - 1e-4:
                    add_mp_cut(master, x, z, eta, k, Q_k, pi_cap, pi_dem, pi_yz, d_k, data, cacher_metas[k], callback=False)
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

    mip_cr_new  = [0]
    mip_cr_hits = [0]
    mip_cuts    = [0]

    def mp_benders_callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return

        x_cb   = {j: model.cbGetSolution(x[j]) for j in range(data.n_machines)}
        z_cb   = {arc: model.cbGetSolution(z[arc]) for arc in data.arcs}
        eta_cb = {k: model.cbGetSolution(eta[k]) for k in scenarios}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(evaluate_scenario, k, x_cb, z_cb, cachers[k], cacher_metas[k], data)
                for k in scenarios
            ]
            
            for future in futures:
                k, is_hit, Q_k, pi_cap, pi_dem, pi_yz, d_k = future.result()
                
                if Q_k is None:
                    continue

                if is_hit:
                    mip_cr_hits[0] += 1
                else:
                    mip_cr_new[0] += 1

                if eta_cb[k] < Q_k - 1e-6:
                    add_mp_cut(model, x, z, eta, k, Q_k, pi_cap, pi_dem, pi_yz, d_k, data, cacher_metas[k], callback=True)
                    mip_cuts[0] += 1

    master.optimize(mp_benders_callback)

    elapsed   = time.time() - t_start
    obj_val   = master.ObjVal if master.SolCount > 0 else float("nan")
    x_sol     = {j: x[j].X for j in range(data.n_machines)} if master.SolCount > 0 else {}
    z_sol     = {arc: z[arc].X for arc in data.arcs}          if master.SolCount > 0 else {}
    
    tot_cached = sum(len(c.cache) for c in cachers)

    if verbose:
        print(f"\n{'='*60}")
        print(f"CUSTOM MP-BENDERS RESULT")
        print(f"  Objective value   : {obj_val:.6f}")
        print(f"  Lazy cuts added   : {mip_cuts[0]}")
        print(f"  Total CRs cached  : {tot_cached}")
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
        "total_crs":  tot_cached,
        "mip_cuts":   mip_cuts[0],
        "status":     master.Status,
    }


if __name__ == "__main__":
    fname = sys.argv[1] if len(sys.argv) > 1 else "data/small_example.txt"
    data = readdata(fname)
    print(data.summary())
    run_mp_benders(data, verbose=True)
