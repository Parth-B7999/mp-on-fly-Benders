# Multi-Parametric Benders Decomposition On-the-Fly

This repository contains the implementation of a highly scalable, custom Multi-Parametric (MP) Benders Decomposition algorithm used to solve two-stage stochastic supply chain network design problems under uncertainty.

## Overview

The problem is structured to minimize capital investment (opening facilities and transport arcs) in the first stage, and routing penalty costs across various demand scenarios in the second stage. Standard methods like Monolithic MILP or Classical Benders Decomposition struggle at massive scales (e.g., 800+ scenarios). 

Instead of relying on slow, vertex-enumeration engines like `PPOPT`, we built a **custom `SimpleMPCacher`** that interfaces natively with Gurobi's LP sensitivity engine. By extracting the optimal basis matrix ($B^{-1}$), we analytically evaluate Benders cuts in $\mathcal{O}(1)$ time using rapid NumPy matrix multiplication for any Right-Hand Side (RHS) parameterized Linear Program (mpLP). 

The algorithm natively leverages Python's `ThreadPoolExecutor` to evaluate fractional and integer cuts across hundreds of scenarios simultaneously.

## Features
- **Custom `SimpleMPCacher`**: Bypasses PPOPT completely. Extracts $B^{-1}$ directly from Gurobi's `CBasis` and `VBasis` for exact analytical sensitivity.
- **$\mathcal{O}(1)$ Cut Evaluation**: Validates optimal LP bases across scenarios instantaneously via primal feasibility checks ($B^{-1}\theta \ge 0$).
- **Parallel Benders Execution**: Dispatches 800+ independent scenario evaluations to worker threads. NumPy matrix operations automatically release the Python Global Interpreter Lock (GIL).
- **Supports RHS-mpLPs**: Fully compatible with any parameterized LP where parameters $\theta$ exclusively modify the RHS constraints.

## Project Structure
- `src/`: Python source code containing the Monolithic solver, Classic Benders solver, and both the Sequential and Parallel custom MP-Benders on-the-fly solvers.
- `data/`: Dataset definitions including small, medium, and large supply chain networks.
- `report/`: The final LaTeX report detailing the exact mathematical formulation, limitations of PPOPT, and benchmark performance.

## Benchmarks
On an 800-scenario dataset with 20 Machines and 20 Jobs:
- Monolithic: 143.78s
- Classic Benders: 422.67s
- **MP-Benders (Parallel): 81.88s** (5.1x faster than Classic Benders)

## Requirements
Ensure you have the following installed:
```
gurobipy>=10.0.0
numpy>=1.20.0
networkx>=2.5
```
*Note: A valid Gurobi license is required to run the optimization models.*

## Usage
To benchmark all algorithms across all dataset sizes, run:
```bash
cd src
python3 benchmark_all.py
```
