"""
===============================================================================
PRACTICAL 4.2: Quadratic Programming using Wolfe's Modified Simplex Method
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
Apply Wolfe's method for solving the quadratic programming problem:
  Maximize  Z = 4*x1 + 6*x2 - 2*x1^2 - 2*x1*x2 - 2*x2^2
  Subject to:
    x1 + 2*x2 <= 2
    x1 >= 0, x2 >= 0

WOLFE'S METHOD FORMULATION (KKT CONDITIONS):
  Lagrangian:
    L = 4*x1 + 6*x2 - 2*x1^2 - 2*x1*x2 - 2*x2^2
        - l1*(x1 + 2*x2 - 2) + u1*x1 + u2*x2

  KKT Linear Equations (with slack s1 and artificial variables A1, A2):
    (1) 4*x1 + 2*x2 + 1*l1 - 1*u1 + 0*u2 + 0*s1 + 1*A1 + 0*A2 = 4
    (2) 2*x1 + 4*x2 + 2*l1 + 0*u1 - 1*u2 + 0*s1 + 0*A1 + 1*A2 = 6
    (3) 1*x1 + 2*x2 + 0*l1 + 0*u1 + 0*u2 + 1*s1 + 0*A1 + 0*A2 = 2

  Complementary Slackness (Restricted Basis Entry):
    x1 * u1 = 0,   x2 * u2 = 0,   l1 * s1 = 0

  Phase-I Auxiliary Objective:
    Maximize Z* = -A1 - A2   (equivalently, Minimize W = A1 + A2)

REQUIRED LIBRARIES:
  # No external pip install required (uses standard Python 'fractions' module)
===============================================================================
"""

# =============================================================================
# BLOCK 1: Import Standard Library & Define Problem / Tableau Setup
# -----------------------------------------------------------------------------
# - fractions.Fraction: Performs exact rational arithmetic in every tableau
#   so there are zero floating-point rounding errors (gives exact 1/3, 5/6).
# - Defines all variables in Wolfe's Phase-I tableau:
#     x1, x2 : Decision variables
#     l1     : Lagrange multiplier (lambda_1) for constraint x1 + 2*x2 <= 2
#     u1, u2 : Dual multipliers (mu_1, mu_2) for non-negativity x1, x2 >= 0
#     s1     : Slack variable for constraint x1 + 2*x2 + s1 = 2
#     A1, A2 : Artificial variables added to the two KKT stationarity equations
# =============================================================================
from fractions import Fraction as F

VARS = ["x1", "x2", "l1", "u1", "u2", "s1", "A1", "A2"]

# Complementary pairs for Wolfe's restricted basis entry rule:
# A variable cannot enter the basis if its partner is already in the basis
# (unless that partner is the leaving variable in the same pivot).
COMPLEMENT = {
    "x1": "u1", "u1": "x1",
    "x2": "u2", "u2": "x2",
    "l1": "s1", "s1": "l1",
}

# Phase-I objective coefficients: Maximize Z* = -A1 - A2
cj = [F(0), F(0), F(0), F(0), F(0), F(0), F(-1), F(-1)]

# Initial constraint matrix [coefficients | RHS]
# Row 0: 4*x1 + 2*x2 + 1*l1 - 1*u1 + 0*u2 + 0*s1 + 1*A1 + 0*A2 = 4
# Row 1: 2*x1 + 4*x2 + 2*l1 + 0*u1 - 1*u2 + 0*s1 + 0*A1 + 1*A2 = 6
# Row 2: 1*x1 + 2*x2 + 0*l1 + 0*u1 + 0*u2 + 1*s1 + 0*A1 + 0*A2 = 2
T = [
    [F(4), F(2), F(1), F(-1), F(0), F(0), F(1), F(0), F(4)],
    [F(2), F(4), F(2), F(0), F(-1), F(0), F(0), F(1), F(6)],
    [F(1), F(2), F(0), F(0), F(0), F(1), F(0), F(0), F(2)],
]

# Starting basic variables: A1 (index 6), A2 (index 7), s1 (index 5)
basis = [6, 7, 5]


def fmt(v):
    """Format a Fraction cleanly as an integer if denominator is 1, else 'a/b'."""
    return str(v.numerator) if v.denominator == 1 else f"{v}"


def objective_z(x1, x2):
    """Evaluate the original quadratic objective Z = 4x1 + 6x2 - 2x1^2 - 2x1x2 - 2x2^2."""
    return 4 * x1 + 6 * x2 - 2 * (x1**2) - 2 * x1 * x2 - 2 * (x2**2)


# =============================================================================
# BLOCK 2: Tableau Display Helper
# -----------------------------------------------------------------------------
# Prints each iteration of Wolfe's Modified Simplex Tableau with CB, Basis,
# all variable columns, RHS (b), Ratio column, Zj row, Cj - Zj row, and
# entering/leaving variable details.
# =============================================================================
def print_tableau(T, basis, cj, zj, net, number, enter=None, leave=None, ratios=None):
    print(f"\nWolfe's Simplex Tableau {number}")
    head = f"{'CB':>5} {'Basis':>6} " + "".join(f"{v:>7}" for v in VARS)
    head += f"{'RHS':>8}{'Ratio':>9}"
    print(head)
    print("-" * len(head))

    for i, row in enumerate(T):
        r_str = ""
        if ratios and ratios[i] is not None:
            r_str = fmt(ratios[i])
        print(
            f"{fmt(cj[basis[i]]):>5} {VARS[basis[i]]:>6} "
            + "".join(f"{fmt(v):>7}" for v in row[:-1])
            + f"{fmt(row[-1]):>8}{r_str:>9}"
        )

    print("-" * len(head))
    print(
        f"{'Zj':>12} "
        + "".join(f"{fmt(v):>7}" for v in zj[:-1])
        + f"{fmt(zj[-1]):>8}"
    )
    print(f"{'Cj-Zj':>12} " + "".join(f"{fmt(v):>7}" for v in net))

    if enter is not None:
        print(
            f"Entering: {VARS[enter]} | Leaving: {VARS[basis[leave]]} "
            f"| Pivot element: {fmt(T[leave][enter])}"
        )
    else:
        print("All eligible Cj-Zj <= 0 and Z* = 0 -> Optimal KKT solution reached!")


# =============================================================================
# BLOCK 3: Wolfe's Modified Simplex Method (with Restricted Basis Entry)
# -----------------------------------------------------------------------------
# Working of this block:
#   1. Computes Zj and Cj - Zj for every column.
#   2. Identifies all candidate entering variables with (Cj - Zj) > 0 that
#      satisfy Wolfe's Restricted Basis Entry rule:
#        - A variable `v` can enter only if its complementary partner is NOT
#          currently in the basis (or is leaving in this pivot / has value 0).
#   3. Picks the eligible variable with the largest positive (Cj - Zj).
#   4. Uses the minimum positive ratio test (RHS / pivot_col) to choose the
#      leaving variable (breaking ties in favor of artificial variables leaving).
#   5. Performs Gauss-Jordan pivoting and updates the basis until optimality.
# =============================================================================
print("=" * 72)
print("PRACTICAL 4.2: QUADRATIC PROGRAMMING (WOLFE'S MODIFIED SIMPLEX METHOD)")
print("=" * 72)
print("Maximize Z = 4x1 + 6x2 - 2x1^2 - 2x1*x2 - 2x2^2")
print("Subject to: x1 + 2x2 <= 2,  x1 >= 0,  x2 >= 0")

m, n_vars = len(T), len(VARS)
iteration = 1

while True:
    # Compute Zj row (including RHS value Z*) and net evaluation row Cj - Zj
    zj = [
        sum(cj[basis[i]] * T[i][k] for i in range(m))
        for k in range(n_vars + 1)
    ]
    net = [cj[k] - zj[k] for k in range(n_vars)]

    # Determine which variables currently have positive values in the basis
    basic_names = {VARS[basis[i]] for i in range(m)}

    # Find eligible entering columns with Cj - Zj > 0 obeying complementary slackness
    eligible = []
    for k in range(n_vars):
        if net[k] <= 0:
            continue
        var_name = VARS[k]
        partner = COMPLEMENT.get(var_name)

        # Compute ratios for column k to see who would leave if k enters
        ratios_k = [
            T[i][-1] / T[i][k] if T[i][k] > 0 else None
            for i in range(m)
        ]
        valid_rows = [i for i in range(m) if ratios_k[i] is not None]
        if not valid_rows:
            continue

        # Pick leaving row (min ratio; tie-break: artificial variable leaves first)
        leave_k = min(
            valid_rows,
            key=lambda i: (ratios_k[i], 0 if VARS[basis[i]].startswith("A") else 1)
        )

        # Restricted basis entry check:
        # Allowed if partner is not in basis, OR partner is the leaving variable
        if partner is None or partner not in basic_names or VARS[basis[leave_k]] == partner:
            eligible.append((net[k], k, leave_k, ratios_k))

    # Optimality reached if no eligible variable has Cj - Zj > 0
    if not eligible:
        print_tableau(T, basis, cj, zj, net, iteration)
        break

    # Select the eligible variable with the maximum Cj - Zj
    _, enter, leave, ratios = max(eligible, key=lambda item: item[0])
    print_tableau(T, basis, cj, zj, net, iteration, enter, leave, ratios)

    # Gauss-Jordan Pivot
    piv = T[leave][enter]
    T[leave] = [v / piv for v in T[leave]]
    for i in range(m):
        if i != leave and T[i][enter] != 0:
            factor = T[i][enter]
            T[i] = [T[i][k] - factor * T[leave][k] for k in range(n_vars + 1)]

    basis[leave] = enter
    iteration += 1


# =============================================================================
# BLOCK 4: Extract Final Solution, Verify Constraints & Compute Maximum Z
# -----------------------------------------------------------------------------
# Reads all variable values from the optimal Wolfe tableau, checks that both
# artificial variables are zero (feasible KKT point found), verifies
# complementary slackness, and computes the exact maximum objective value Z.
# =============================================================================
values = {v: F(0) for v in VARS}
for i, b_idx in enumerate(basis):
    values[VARS[b_idx]] = T[i][-1]

x1_opt = values["x1"]
x2_opt = values["x2"]
z_opt = objective_z(x1_opt, x2_opt)

print("\n" + "=" * 72)
print("OPTIMAL SOLUTION (FROM FINAL WOLFE TABLEAU)")
print("=" * 72)
print(f"x1 = {fmt(x1_opt)}  ({float(x1_opt):.6f})")
print(f"x2 = {fmt(x2_opt)}  ({float(x2_opt):.6f})")
print(f"l1 = {fmt(values['l1'])},  u1 = {fmt(values['u1'])},  u2 = {fmt(values['u2'])},  s1 = {fmt(values['s1'])}")
print(f"Artificial variables: A1 = {fmt(values['A1'])},  A2 = {fmt(values['A2'])}")
print(f"Maximum value of Z  = {fmt(z_opt)}  ({float(z_opt):.6f})")

print("\nVERIFICATION:")
print(f"  Primal constraint (x1 + 2*x2 <= 2): {fmt(x1_opt + 2 * x2_opt)} <= 2  -> {x1_opt + 2 * x2_opt <= 2}")
print(f"  Complementary slackness:")
print(f"    x1 * u1 = {fmt(x1_opt * values['u1'])}")
print(f"    x2 * u2 = {fmt(x2_opt * values['u2'])}")
print(f"    l1 * s1 = {fmt(values['l1'] * values['s1'])}")
