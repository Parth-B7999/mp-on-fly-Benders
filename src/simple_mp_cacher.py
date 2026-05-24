import numpy as np
import scipy.sparse as sp
import gurobipy as gp
from gurobipy import GRB

class SimpleMPCacher:
    def __init__(self, A, c, sense):
        """
        A: m x n sparse constraint matrix (scipy.sparse)
        c: n x 1 objective vector
        sense: list of m strings, '<' or '>' or '='
        """
        self.m, self.n = A.shape
        self.c = np.array(c).flatten()
        
        # Build A_bar = [A | Slacks]
        slacks = np.zeros((self.m, self.m))
        for i, s in enumerate(sense):
            if s == '<': slacks[i, i] = 1.0
            elif s == '>': slacks[i, i] = -1.0
        
        self.A_bar = sp.hstack([A, sp.csc_matrix(slacks)]).tocsc()
        self.c_bar = np.concatenate([self.c, np.zeros(self.m)])
        
        self.cache = []  # List of dicts: {'B_inv': B_inv, 'pi': pi}
        self.hits = 0
        self.misses = 0

    def evaluate(self, theta, tol=1e-6):
        """
        Check if theta is in any cached Critical Region.
        theta is exactly the RHS vector for all constraints (F = I).
        Returns duals pi if hit, else None.
        """
        for entry in self.cache:
            # x_B = B^{-1} * theta
            x_B = entry['B_inv'] @ theta
            if np.all(x_B >= -tol):
                self.hits += 1
                return entry['pi']
        self.misses += 1
        return None

    def add_basis(self, v_basis, c_basis):
        """
        Extract B and add to cache given Gurobi VBasis and CBasis arrays.
        """
        basic_cols = []
        # Structural variables
        for j, vb in enumerate(v_basis):
            if vb == 0:  # 0 means BASIC in Gurobi
                basic_cols.append(j)
        
        # Slack variables
        for i, cb in enumerate(c_basis):
            if cb == 0:  # 0 means BASIC
                basic_cols.append(self.n + i)
                
        # B must be m x m
        if len(basic_cols) != self.m:
            # Degenerate case where Gurobi gives different number? 
            # Standard LP simplex always gives exactly m basic columns.
            print(f"Warning: expected {self.m} basic cols, got {len(basic_cols)}")
            return
        
        B = self.A_bar[:, basic_cols].toarray()
        
        try:
            B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            # Singular basis? Should not happen for optimal BFS
            return
            
        # Duals pi = (B^T)^{-1} c_B
        c_B = self.c_bar[basic_cols]
        pi = B_inv.T @ c_B
        
        # Check if already in cache (simple Frobenius norm diff or just append)
        # For performance, we just append
        self.cache.append({
            'B_inv': B_inv,
            'pi': pi
        })
