"""
data.py — Data reader for HW3 Flexible Machine Scheduling Problem.

Data file format (matches Julia flexmachine-int.jl exactly, 0-indexed in Python):
  n_machines
  n_jobs
  n_scenarios
  budget
  n_arcs
  [n_arcs lines]: job_i  machine_j  rate  fcost
  [n_jobs values]: machine purchase cost[j]
  [n_jobs values]: penalty[i]
  [n_scenarios blocks of n_jobs values]: demand[job_i, scenario_k]

Arc key: (job_i, machine_j) — job i is processed on machine j at rate r[i,j].
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class OptData:
    """All problem data for the HW3 stochastic flexible machine scheduling problem."""
    n_machines: int          # Number of machines
    n_jobs: int              # Number of jobs / products
    n_scenarios: int         # Number of demand scenarios
    budget: float            # Capital budget (first-stage)
    arcs: List[Tuple]        # List of (job_i, machine_j) tuples (0-indexed)
    rates: Dict              # rates[(i,j)] = production rate of job i on machine j
    costs: Dict              # costs[j]    = variable cost per unit capacity of machine j
    fcosts: Dict             # fcosts[(i,j)] = fixed cost to open arc (i,j)
    penalties: Dict          # penalties[i] = shortfall penalty per unit for job i
    dem_scens: Dict          # dem_scens[(i,k)] = demand for job i in scenario k

    @property
    def d_max(self) -> float:
        """Maximum demand across all jobs and scenarios."""
        return max(self.dem_scens.values())

    @property
    def d_min(self) -> float:
        """Minimum demand across all jobs and scenarios."""
        return min(self.dem_scens.values())

    def summary(self) -> str:
        return (
            f"OptData: {self.n_machines} machines, {self.n_jobs} jobs, "
            f"{self.n_scenarios} scenarios, {len(self.arcs)} arcs\n"
            f"  Budget: {self.budget}\n"
            f"  Demand range: [{self.d_min:.1f}, {self.d_max:.1f}]"
        )


def readdata(filename: str) -> OptData:
    """
    Parse the HW3 data file and return an OptData object.
    All indices are 0-based in the returned object (data file is 1-based).
    """
    with open(filename, 'r') as f:
        raw = f.read().split()

    flt = [float(v) for v in raw]
    idx = 0  # current read position

    def next_int():
        nonlocal idx
        v = int(flt[idx]); idx += 1; return v

    def next_float():
        nonlocal idx
        v = flt[idx]; idx += 1; return v

    n_machines = next_int()
    n_jobs     = next_int()
    n_scenarios = next_int()
    budget     = next_float()
    n_arcs     = next_int()

    # Read arcs: each line is "job_i  machine_j  rate  fcost"  (1-indexed in file)
    rates  = {}
    fcosts = {}
    for _ in range(n_arcs):
        i = next_int() - 1          # 0-indexed job
        j = next_int() - 1          # 0-indexed machine
        rates[(i, j)]  = next_float()
        fcosts[(i, j)] = next_float()

    arcs = sorted(rates.keys())     # canonical sorted order

    # Read machine purchase costs (n_jobs values — one per "machine slot")
    # Note: Julia uses costs = zeros(njobs) but indexes machines 1:nmch
    # In hw3data the costs vector has n_jobs = n_machines entries
    costs = {}
    for j in range(n_jobs):
        costs[j] = next_float()

    # Read shortfall penalties (n_jobs values)
    # Julia reads n_jobs+1 entries (inclusive range bug) but only uses [1:njobs]
    # We read exactly n_jobs values here which is correct.
    penalties = {}
    for i in range(n_jobs):
        penalties[i] = next_float()

    # Read demand scenarios: n_scenarios blocks of n_jobs values
    # Julia inner loop: for j in 1:njobs → dem_scens[j, k]
    dem_scens = {}
    for k in range(n_scenarios):
        for i in range(n_jobs):
            dem_scens[(i, k)] = next_float()

    return OptData(
        n_machines=n_machines,
        n_jobs=n_jobs,
        n_scenarios=n_scenarios,
        budget=budget,
        arcs=arcs,
        rates=rates,
        costs=costs,
        fcosts=fcosts,
        penalties=penalties,
        dem_scens=dem_scens,
    )


if __name__ == "__main__":
    import sys, os
    fname = sys.argv[1] if len(sys.argv) > 1 else "data/small_example.txt"
    if not os.path.exists(fname):
        # Try relative to script location
        base = os.path.dirname(os.path.abspath(__file__))
        fname = os.path.join(base, fname)
    data = readdata(fname)
    print(data.summary())
    print(f"  Arcs: {data.arcs[:5]} ...")
    print(f"  Rates sample: {dict(list(data.rates.items())[:3])}")
    print(f"  Costs: {data.costs}")
    print(f"  Penalties: {data.penalties}")
    print(f"  dem_scens[(0,0)] = {data.dem_scens[(0,0)]}")
    print(f"  dem_scens[(4,399)] = {data.dem_scens.get((data.n_jobs-1, data.n_scenarios-1), 'N/A')}")
