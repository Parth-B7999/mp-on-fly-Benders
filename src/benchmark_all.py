#%% Imports and Setup
import sys
import os
import time

from data import readdata
from monolithic import build_and_solve_monolithic as run_monolithic
from benders_classic import run_classical_benders as run_benders
from mp_benders_on_the_fly import run_mp_benders as run_mp_seq
from mp_benders_on_the_fly_parallel import run_mp_benders as run_mp_par

# Suppress excessive Gurobi logs for cleaner benchmark output
import gurobipy as gp
gp.setParam('OutputFlag', 0)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")

datasets = [
    ("Small", os.path.join(BASE_DIR, "data", "small_example.txt")),
    ("Medium", os.path.join(BASE_DIR, "data", "hw3data-sip-med.txt")),
    ("Large", os.path.join(BASE_DIR, "data", "hw3data-sip-large.txt"))
]

results = []

def benchmark(dataset_name, filepath):
    print(f"\n=========================================")
    print(f" BENCHMARKING: {dataset_name} ({filepath})")
    print(f"=========================================")
    
    data = readdata(filepath)
    
    # 1. Monolithic
    print("\n--- Running Monolithic ---")
    t0 = time.time()
    res_mono = run_monolithic(data)
    t_mono = time.time() - t0
    print(f"  Obj: {res_mono['obj']:.2f} | Time: {t_mono:.2f}s")
    
    # 2. Benders Classic
    print("\n--- Running Classic Benders ---")
    t0 = time.time()
    res_class = run_benders(data)
    t_class = time.time() - t0
    print(f"  Obj: {res_class['obj']:.2f} | Time: {t_class:.2f}s")
    
    # 3. MP Benders On-the-Fly (Sequential)
    print("\n--- Running MP Benders (Sequential) ---")
    res_seq = run_mp_seq(data, verbose=False)
    print(f"  Obj: {res_seq['obj']:.2f} | Time: {res_seq['elapsed']:.2f}s | Cache Size: {res_seq.get('total_crs', 0)}")
    
    # 4. MP Benders On-the-Fly (Parallel)
    print("\n--- Running MP Benders (Parallel) ---")
    res_par = run_mp_par(data, verbose=False)
    print(f"  Obj: {res_par['obj']:.2f} | Time: {res_par['elapsed']:.2f}s | Cache Size: {res_par.get('total_crs', 0)}")
    
    results.append({
        "dataset": dataset_name,
        "mono_time": t_mono,
        "class_time": t_class,
        "seq_time": res_seq['elapsed'],
        "seq_hits": res_seq.get('total_crs', 0),
        "par_time": res_par['elapsed'],
        "par_hits": res_par.get('total_crs', 0)
    })

#%% Run Benchmarks
for name, filepath in datasets:
    benchmark(name, filepath)

#%% Print Final Report Summary
print("\n" + "="*60)
print(" FINAL BENCHMARK REPORT ")
print("="*60)
print(f"{'Dataset':<10} | {'Mono':<8} | {'Classic':<8} | {'MP (Seq)':<10} | {'MP (Par)':<10}")
print("-" * 60)
for r in results:
    print(f"{r['dataset']:<10} | {r['mono_time']:<7.2f}s | {r['class_time']:<7.2f}s | {r['seq_time']:<8.2f}s | {r['par_time']:<8.2f}s")
print("="*60)
