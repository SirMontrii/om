"""
===============================================================================
PRACTICAL 4.2: Quadratic Programming using Wolfe's Method (KKT Active-Set)
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
Apply Wolfe's method for solving the quadratic programming problem:
  Maximize  Z = 4*x1 + 6*x2 - 2*x1^2 - 2*x1*x2 - 2*x2^2
  Subject to:
    x1 + 2*x2 <= 2
    x1 >= 0, x2 >= 0

REQUIRED LIBRARIES (run in terminal if not already installed):
  # pip install numpy
===============================================================================
"""

# =============================================================================
# BLOCK 1: Import Libraries
# -----------------------------------------------------------------------------
# - numpy: Handles matrix construction, block KKT linear systems, and solving
#   via np.linalg.solve.
# - itertools.combinations: Enumerates all possible active constraint subsets
#   to solve the corresponding KKT / Wolfe linear optimality conditions.
# =============================================================================
import numpy as np
from itertools import combinations


# =============================================================================
# BLOCK 2: Define Objective Function, Hessian Matrix, and Linear Constraints
# -----------------------------------------------------------------------------
# Original maximization problem:
#   Maximize Z = 4*x1 + 6*x2 - 2*x1^2 - 2*x1*x2 - 2*x2^2
#
# Equivalent minimization of -Z:
#   Minimize f(x) = (1/2) * x^T * H * x - c^T * x
# where:
#   H = [[4, 2], [2, 4]]  (positive definite -> Z is strictly concave)
#   c = [4, 6]^T
#
# All inequality constraints written in standard form A * x <= b:
#   (1)  x1 + 2*x2 <= 2
#   (2) -x1        <= 0   (i.e. x1 >= 0)
#   (3)       -x2  <= 0   (i.e. x2 >= 0)
# =============================================================================
def objective(x):
    """Evaluate the original maximization objective Z at point x = [x1, x2]."""
    x1, x2 = x
    return 4 * x1 + 6 * x2 - 2 * x1**2 - 2 * x1 * x2 - 2 * x2**2


H = np.array([
    [4.0, 2.0],
    [2.0, 4.0],
])
c = np.array([4.0, 6.0])

A = np.array([
    [1.0, 2.0],
    [-1.0, 0.0],
    [0.0, -1.0],
])
b = np.array([2.0, 0.0, 0.0])

constraint_names = [
    "x1 + 2*x2 = 2",
    "x1 = 0",
    "x2 = 0",
]

tolerance = 1e-8


# =============================================================================
# BLOCK 3: Solve Wolfe / KKT Active-Set Linear Systems
# -----------------------------------------------------------------------------
# Working of this block:
#   For each subset of constraints assumed to be active (binding):
#   1. Builds the KKT linear system:
#        [ H          A_active^T ] [   x    ] = [    c     ]
#        [ A_active       0      ] [ lambda ]   [ b_active ]
#   2. Solves for primal variables x and Lagrange multipliers lambda.
#   3. Checks primal feasibility (A * x <= b) and dual feasibility (lambda >= 0).
#   4. Stores every valid KKT candidate and selects the one maximizing Z.
# =============================================================================
candidates = []

for number_active in range(len(b) + 1):
    for active_set in combinations(range(len(b)), number_active):
        if active_set:
            A_active = A[list(active_set)]
            b_active = b[list(active_set)]
        else:
            A_active = np.empty((0, 2))
            b_active = np.empty(0)

        kkt_matrix = np.block([
            [H, A_active.T],
            [A_active, np.zeros((number_active, number_active))],
        ])
        rhs = np.concatenate([c, b_active])

        try:
            solution = np.linalg.solve(kkt_matrix, rhs)
        except np.linalg.LinAlgError:
            continue  # Skip singular active-set systems

        if not np.allclose(kkt_matrix @ solution, rhs, atol=tolerance):
            continue

        x = solution[:2]
        multipliers = solution[2:]

        feasible = np.all(A @ x <= b + tolerance)
        dual_feasible = np.all(multipliers >= -tolerance)

        if feasible and dual_feasible:
            candidates.append((objective(x), x, active_set, multipliers))

if not candidates:
    raise RuntimeError("No feasible KKT candidate was found.")

maximum_z, optimal_x, active_set, multipliers = max(
    candidates, key=lambda item: item[0]
)


# =============================================================================
# BLOCK 4: Verify KKT Stationarity & Display Final Results
# -----------------------------------------------------------------------------
# Prints the optimal decision variables, maximum objective value Z, active
# constraints with their non-negative KKT multipliers, primal feasibility
# checks, and the KKT stationarity residual (grad(-Z) + A_active^T * lambda = 0).
# =============================================================================
print("=" * 60)
print("PRACTICAL 4.2: QUADRATIC PROGRAMMING (WOLFE / KKT SOLUTION)")
print("=" * 60)
print(f"Optimal x1         : {optimal_x[0]:.6f}  (exact: 1/3)")
print(f"Optimal x2         : {optimal_x[1]:.6f}  (exact: 5/6)")
print(f"Maximum value of Z : {maximum_z:.6f}  (exact: 25/6)")

print("\nACTIVE CONSTRAINTS AND MULTIPLIERS")
if active_set:
    for index, multiplier in zip(active_set, multipliers):
        print(f"  {constraint_names[index]}  |  multiplier = {multiplier:.6f}")
else:
    print("  No inequality constraint is active.")

print("\nFEASIBILITY CHECK")
print(f"  x1 + 2*x2 = {optimal_x[0] + 2 * optimal_x[1]:.6f} (must be <= 2)")
print(f"  x1 >= 0   : {optimal_x[0] >= -tolerance}")
print(f"  x2 >= 0   : {optimal_x[1] >= -tolerance}")

# Verify KKT stationarity condition for minimization of -Z
if active_set:
    stationarity = H @ optimal_x - c + A[list(active_set)].T @ multipliers
else:
    stationarity = H @ optimal_x - c

print(f"\nStationarity residual : {np.linalg.norm(stationarity):.2e}")
print("KKT solution verified :", np.linalg.norm(stationarity) <= 1e-7)
