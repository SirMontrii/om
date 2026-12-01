"""
===============================================================================
PRACTICAL 1.2: Boat Production Planning using the Simplex Method
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
A boats company makes three different kinds of boats. All can be made profitably
in this company, but the company's monthly production is constrained by the
limited amount of labor, wood, and screws available each month. The director
will choose the combination of boats that maximizes his revenue in view of the
information given in the following table:

  Input                 | Row Boat | Canoe | Kayak | Monthly Available
  ----------------------|----------|-------|-------|-------------------
  Labor (in hours)      |    12    |   7   |   9   | 1,260 hrs
  Wood (in board feet)  |    22    |  18   |  16   | 19,008 board feet
  Screws (in kg)        |     2    |   4   |   3   | 396 kg
  Selling price (Rs.)   |  4,000   | 2,000 | 5,000 |

Tasks:
  (a) Formulate the above as a linear programming problem.
  (b) Solve it by the simplex method. From the optimal table of the solved LPP,
      answer the following questions:
  (c) How many boats of each type will be produced and what will be the
      resulting revenue?
  (d) Which, if any, of the resources are not fully utilized? If so, how much
      spare capacity is left?
  (e) How much wood will be used to make all of the boats given in the optimal
      solution?
  (f) Write all the associated program codes in Python.

FORMULATION:
  Decision variables:
    x1 = number of Row boats produced per month
    x2 = number of Canoes produced per month
    x3 = number of Kayaks produced per month

  Maximize Z = 4000*x1 + 2000*x2 + 5000*x3
  Subject to:
    12*x1 +  7*x2 +  9*x3 <= 1260    (Labor, hours)
    22*x1 + 18*x2 + 16*x3 <= 19008   (Wood, board feet)
     2*x1 +  4*x2 +  3*x3 <= 396     (Screws, kg)
    x1, x2, x3 >= 0

REQUIRED LIBRARIES (run in terminal if not already installed):
  # pip install numpy scipy matplotlib
===============================================================================
"""

# =============================================================================
# BLOCK 1: Import Libraries and Configure Plotting Backend
# -----------------------------------------------------------------------------
# - fractions.Fraction: Performs exact rational arithmetic in every Simplex
#   tableau (eliminates floating-point rounding errors).
# - matplotlib: Generates a stacked bar chart showing resource utilization
#   versus spare capacity at the optimal solution.
# - scipy.optimize.linprog: Independently verifies the Simplex solution.
# =============================================================================
from fractions import Fraction as F
import matplotlib
matplotlib.use("Agg")  # Remove this line & add plt.show() if you want a popup window
import matplotlib.pyplot as plt
from scipy.optimize import linprog


# =============================================================================
# BLOCK 2: Define Problem Data and Formatting Helper
# -----------------------------------------------------------------------------
# Stores boat names, resource names/units, objective coefficients (selling
# prices), constraint matrix A, RHS availability vector b, and variable names
# including slack variables s1 (Labor), s2 (Wood), and s3 (Screws).
# =============================================================================
boats = ["Row boat", "Canoe", "Kayak"]
resources = ["Labor", "Wood", "Screws"]
units = ["hours", "board feet", "kg"]

c = [4000, 2000, 5000]  # Selling price per boat (Rs.)
A = [
    [12, 7, 9],         # Labor per boat (hours)
    [22, 18, 16],       # Wood per boat (board feet)
    [2, 4, 3],          # Screws per boat (kg)
]
b = [1260, 19008, 396]  # Monthly resource availability

VARS = ["x1", "x2", "x3", "s1", "s2", "s3"]


def fmt(v):
    """Format a Fraction cleanly as an integer if denominator is 1, else 'a/b'."""
    return str(v.numerator) if v.denominator == 1 else f"{v}"


# =============================================================================
# BLOCK 3: Simplex Method Implementation (Exact Fraction Tableau)
# -----------------------------------------------------------------------------
# Working of this block:
#   1. Builds the initial Simplex tableau with slack variables (s1, s2, s3)
#      forming the starting basis.
#   2. In each iteration:
#      - Computes Zj = sum(CB_i * a_ij) and net evaluation row (Cj - Zj).
#      - Selects the entering variable with the largest positive (Cj - Zj).
#      - Stops if all (Cj - Zj) <= 0 (optimality condition reached).
#      - Computes minimum positive ratios (b_i / a_i,enter) to pick the
#        leaving variable.
#      - Performs Gauss-Jordan pivoting to make the pivot element 1 and zero
#        out all other entries in the pivot column.
#   3. Records every tableau in `history` for step-by-step printing.
# =============================================================================
def simplex(c, A, b):
    m, n = len(A), len(c)

    # Construct initial tableau: [A | I | b] using exact Fractions
    T = [
        [F(v) for v in A[i]] + [F(int(i == j)) for j in range(m)] + [F(b[i])]
        for i in range(m)
    ]
    cj = [F(v) for v in c] + [F(0)] * m
    basis = [n + i for i in range(m)]  # Slack variables start in the basis
    history = []

    while True:
        # Compute Zj row (including RHS value Z) and Cj - Zj row
        zj = [
            sum(cj[basis[i]] * T[i][k] for i in range(m))
            for k in range(n + m + 1)
        ]
        net = [cj[k] - zj[k] for k in range(n + m)]

        # Identify column with the most positive Cj - Zj
        enter = max(range(n + m), key=lambda k: net[k])

        step = {
            "T": [row[:] for row in T],
            "basis": basis[:],
            "cj": cj,
            "zj": zj,
            "net": net,
            "enter": None,
            "leave": None,
            "ratios": None,
        }
        history.append(step)

        # Optimality check: if all Cj - Zj <= 0, current tableau is optimal
        if net[enter] <= 0:
            break

        # Minimum ratio test for leaving variable
        ratios = [
            T[i][-1] / T[i][enter] if T[i][enter] > 0 else None
            for i in range(m)
        ]
        rows = [i for i in range(m) if ratios[i] is not None]
        if not rows:
            raise ValueError("Unbounded solution")

        leave = min(rows, key=lambda i: ratios[i])
        step.update(enter=enter, leave=leave, ratios=ratios)

        # Pivot operation: normalize pivot row, then eliminate pivot column
        piv = T[leave][enter]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m):
            if i != leave and T[i][enter] != 0:
                factor = T[i][enter]
                T[i] = [
                    T[i][k] - factor * T[leave][k]
                    for k in range(n + m + 1)
                ]

        basis[leave] = enter

    return history


# =============================================================================
# BLOCK 4: Tableau Display Helper
# -----------------------------------------------------------------------------
# Formats and prints each Simplex tableau with CB, Basis, all variable columns,
# RHS (b), Ratio column, Zj row, Cj - Zj row, and pivot details.
# =============================================================================
def print_tableau(step, number):
    T, basis, cj = step["T"], step["basis"], step["cj"]
    print(f"\nSimplex Tableau {number}")
    head = f"{'CB':>6} {'Basis':>6} " + "".join(f"{v:>9}" for v in VARS)
    head += f"{'b':>9}{'Ratio':>10}"
    print(head)
    print("-" * len(head))

    for i, row in enumerate(T):
        ratio = ""
        if step["ratios"] and step["ratios"][i] is not None:
            ratio = fmt(step["ratios"][i])
        print(
            f"{fmt(cj[basis[i]]):>6} {VARS[basis[i]]:>6} "
            + "".join(f"{fmt(v):>9}" for v in row[:-1])
            + f"{fmt(row[-1]):>9}{ratio:>10}"
        )

    print("-" * len(head))
    print(
        f"{'Zj':>13} "
        + "".join(f"{fmt(v):>9}" for v in step["zj"][:-1])
        + f"{fmt(step['zj'][-1]):>9}"
    )
    print(f"{'Cj-Zj':>13} " + "".join(f"{fmt(v):>9}" for v in step["net"]))

    if step["enter"] is not None:
        e, l = step["enter"], step["leave"]
        print(
            f"Entering: {VARS[e]} | Leaving: {VARS[basis[l]]} "
            f"| Pivot element: {fmt(T[l][e])}"
        )
    else:
        print("All Cj-Zj <= 0 -> optimal solution reached")


# =============================================================================
# BLOCK 5: Main Execution - Solve, Extract Answers (c)-(e), Cross-Check & Plot
# -----------------------------------------------------------------------------
# Working of this block:
#   1. Runs the Simplex solver and prints every tableau.
#   2. Reads optimal boat quantities, maximum revenue, spare capacities
#      (slack values), shadow prices, and total wood used from the final tableau.
#   3. Cross-checks the result using scipy.optimize.linprog.
#   4. Plots and saves the resource utilization bar chart as a PNG file.
# =============================================================================
def main():
    print("=" * 66)
    print("PRACTICAL 1.2: BOAT PRODUCTION PLANNING (SIMPLEX METHOD)")
    print("=" * 66)
    print("Maximize Z = 4000x1 + 2000x2 + 5000x3")

    # Run Simplex method and display all tableaux
    history = simplex(c, A, b)
    for k, step in enumerate(history, start=1):
        print_tableau(step, k)

    # Extract final variable values from the optimal tableau
    final = history[-1]
    values = {v: F(0) for v in VARS}
    for i, var in enumerate(final["basis"]):
        values[VARS[var]] = final["T"][i][-1]
    Z = final["zj"][-1]

    # Part (c): Optimal production plan and revenue
    print("\n" + "=" * 66)
    print("(c) OPTIMAL PRODUCTION PLAN")
    print("=" * 66)
    for name, var in zip(boats, ["x1", "x2", "x3"]):
        print(f"{name:<10} ({var}) : {fmt(values[var])}")
    print(f"Maximum revenue : Rs. {int(Z):,}")

    # Part (d): Resource utilization, spare capacity, and shadow prices
    print("\n" + "=" * 66)
    print("(d) RESOURCE UTILIZATION")
    print("=" * 66)
    print(
        f"{'Resource':<9}{'Available':>11}{'Used':>9}{'Spare':>9}"
        f"{'Shadow price (Rs.)':>21}"
    )
    used = []
    for i, (r, u) in enumerate(zip(resources, units)):
        spare = values[f"s{i + 1}"]
        use = b[i] - spare
        used.append(float(use))
        shadow = -final["net"][3 + i]  # Shadow price = -(Cj - Zj) of slack s_i
        print(
            f"{r:<9}{b[i]:>11}{fmt(use):>9}{fmt(spare):>9}"
            f"{float(shadow):>21.2f}"
        )

    # Part (e): Total wood used in the optimal production plan
    print("\n" + "=" * 66)
    print("(e) WOOD USED")
    print("=" * 66)
    wood = sum(A[1][j] * values[f"x{j + 1}"] for j in range(3))
    print(
        f"22({fmt(values['x1'])}) + 18({fmt(values['x2'])}) + "
        f"16({fmt(values['x3'])}) = {fmt(wood)} board feet"
    )

    # Cross-check with scipy.optimize.linprog
    res = linprog(
        [-v for v in c], A_ub=A, b_ub=b,
        bounds=[(0, None)] * 3, method="highs"
    )
    print("\nCross-check with scipy linprog:")
    print(
        f"  x1 = {res.x[0]:.0f}, x2 = {res.x[1]:.0f}, "
        f"x3 = {res.x[2]:.0f}, Z = Rs. {-res.fun:,.0f}"
    )

    # Plot stacked bar chart of resource utilization vs. spare capacity
    pct = [100 * u / a for u, a in zip(used, b)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(resources, pct, color="#2E75B6", width=0.5, label="Used")
    ax.bar(
        resources, [100 - p for p in pct], bottom=pct,
        color="#EEF4FA", edgecolor="#9DC3E6", width=0.5, label="Spare capacity"
    )

    for bar, u, a, unit, p in zip(bars, used, b, units, pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2, 102,
            f"{u:,.0f} / {a:,} {unit}\n({p:.1f}% used)",
            ha="center", va="bottom", fontsize=9
        )

    ax.set_ylim(0, 125)
    ax.set_ylabel("Capacity used (%)")
    ax.set_title("Resource Utilization at the Optimal Solution (Practical 1.2)")
    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    plt.savefig("practical_1_2_resources.png", dpi=200)
    print("\nChart saved as practical_1_2_resources.png")


if __name__ == "__main__":
    main()
