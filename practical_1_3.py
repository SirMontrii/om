"""
===============================================================================
PRACTICAL 1.3: Investment Planning using the Transportation Problem
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
A company wishes to determine an investment strategy for each of the next four
years. Five investment types have been selected, investment capital has been
allocated for each of the coming four years, and maximum investment levels have
been established for each investment type. Amounts invested in any year remain
invested until the end of the four-year planning horizon. The values in the
body of the table are the net return on one rupee invested up to the end of the
planning horizon; for example, a rupee invested in type B at the beginning of
year 1 grows to Rs. 1.90 by the end of the fourth year, a net return of Rs. 0.90.

  Year of    |  A   |  B   |  C   |  D   |  E   | Available (Rs. 000)
  -----------|------|------|------|------|------|--------------------
  Year 1     | 0.80 | 0.90 | 0.60 | 0.75 | 1.00 | 500
  Year 2     | 0.55 | 0.65 | 0.40 | 0.60 | 0.50 | 600
  Year 3     | 0.30 | 0.25 | 0.30 | 0.50 | 0.20 | 750
  Year 4     | 0.15 | 0.12 | 0.25 | 0.35 | 0.10 | 800
  -----------|------|------|------|------|------|--------------------
  Max Invest | 750  | 600  | 500  | 800  | 1000 |
  (Rs. 000)  |      |      |      |      |      |

Objective:
  Determine the amount to be invested at the beginning of each year in each
  investment type so as to maximize the net rupee return for the four-year period.

Tasks:
  (i)   Solve the above transportation problem and get an optimal solution.
  (ii)  Calculate the net return on investment for the planning horizon of four years.
  (iii) Write all the associated program codes in Python.

METHODOLOGY:
  1. Balance the problem by adding a dummy year (supply = 1000, zero return).
  2. Convert maximization to minimization using an opportunity loss matrix
     (Loss = Max Return - Return).
  3. Find an initial basic feasible solution via Vogel's Approximation Method (VAM).
  4. Test and optimize using the MODI (u-v) method.
  5. Cross-check with scipy.optimize.linprog and visualize as a heatmap.

REQUIRED LIBRARIES (run in terminal if not already installed):
  # pip install numpy scipy matplotlib
===============================================================================
"""

# =============================================================================
# BLOCK 1: Import Libraries and Configure Plotting Backend
# -----------------------------------------------------------------------------
# - matplotlib: Generates the heatmap of the optimal investment plan.
#   ("Agg" backend saves the plot cleanly to PNG without needing a GUI.)
# - numpy: Used for array operations in the heatmap.
# - scipy.optimize.linprog: Independently verifies the maximum net return.
# =============================================================================
import matplotlib
# matplotlib.use("Agg")  # Remove this line & add plt.show() if you want a popup window
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog


# =============================================================================
# BLOCK 2: Define Problem Data and Display Helper
# -----------------------------------------------------------------------------
# Stores returns in paise per rupee (exact integers to avoid float precision
# issues), yearly capital availability (supply), and maximum investment limits
# per type (demand) in Rs. 000.
# =============================================================================
rows = ["Year 1", "Year 2", "Year 3", "Year 4"]
cols = ["A", "B", "C", "D", "E"]

# Net return in paise per rupee invested (e.g., 80 = Rs. 0.80)
ret = [
    [80, 90, 60, 75, 100],
    [55, 65, 40, 60, 50],
    [30, 25, 30, 50, 20],
    [15, 12, 25, 35, 10],
]

supply = [500, 600, 750, 800]           # Capital available each year (Rs. 000)
demand = [750, 600, 500, 800, 1000]     # Maximum investment per type (Rs. 000)


def show_matrix(title, M, rnames, cnames, extra_col=None, extra_row=None):
    """Print a formatted 2D matrix with optional supply column and demand row."""
    print(f"\n{title}")
    head = f"{'':<8}" + "".join(f"{c:>8}" for c in cnames)
    if extra_col:
        head += f"{extra_col[0]:>11}"
    print(head)
    for i, r in enumerate(M):
        line = f"{rnames[i]:<8}" + "".join(f"{v:>8}" for v in r)
        if extra_col:
            line += f"{extra_col[1][i]:>11}"
        print(line)
    if extra_row:
        print(f"{extra_row[0]:<8}" + "".join(f"{v:>8}" for v in extra_row[1]))


# =============================================================================
# BLOCK 3: Vogel's Approximation Method (VAM) - Initial Basic Feasible Solution
# -----------------------------------------------------------------------------
# Working of this block:
#   1. For every active row and column, computes the penalty = difference
#      between the two smallest opportunity loss values.
#   2. Picks the row/column with the largest penalty (tie-breaker: lowest cost
#      cell, then largest possible allocation).
#   3. Allocates min(remaining supply, remaining demand) to that cell and
#      crosses off the exhausted row or column (handling degeneracy by closing
#      only one line if both hit zero simultaneously).
#   4. Repeats until all rows and columns are satisfied.
# =============================================================================
def vam(cost, supply, demand):
    m, n = len(supply), len(demand)
    s, d = supply[:], demand[:]
    alloc = [[None] * n for _ in range(m)]
    row_done, col_done = [False] * m, [False] * n
    steps = []

    def penalty(vals):
        vals = sorted(vals)
        return vals[1] - vals[0] if len(vals) > 1 else vals[0]

    while not all(row_done) and not all(col_done):
        live_c = [j for j in range(n) if not col_done[j]]
        live_r = [i for i in range(m) if not row_done[i]]

        rp = {i: penalty([cost[i][j] for j in live_c]) for i in live_r}
        cp = {j: penalty([cost[i][j] for i in live_r]) for j in live_c}
        best = max(list(rp.values()) + list(cp.values()))

        # Collect candidate cells from lines achieving the maximum penalty
        cands = []
        for i in live_r:
            if rp[i] == best:
                j = min(live_c, key=lambda j: cost[i][j])
                cands.append((cost[i][j], -min(s[i], d[j]), "row", i, j))
        for j in live_c:
            if cp[j] == best:
                i = min(live_r, key=lambda i: cost[i][j])
                cands.append((cost[i][j], -min(s[i], d[j]), "col", i, j))

        _, _, kind, i, j = min(cands)
        q = min(s[i], d[j])
        alloc[i][j] = q
        s[i] -= q
        d[j] -= q

        steps.append({
            "row_pen": rp,
            "col_pen": cp,
            "line": kind,
            "cell": (i, j),
            "qty": q,
            "penalty": best,
        })

        # Handle degeneracy: if both supply and demand hit 0, close only one line
        if s[i] == 0 and d[j] == 0:
            if len(live_r) > 1:
                row_done[i] = True
            else:
                col_done[j] = True
        elif s[i] == 0:
            row_done[i] = True
        else:
            col_done[j] = True

    return alloc, steps


# =============================================================================
# BLOCK 4: MODI (u-v) Method - Optimality Test & Closed-Loop Improvement
# -----------------------------------------------------------------------------
# Working of this block:
#   1. Solves u_i + v_j = c_ij for all basic (allocated) cells, setting u = 0
#      for the row with the most allocations.
#   2. Computes opportunity costs d_ij = c_ij - (u_i + v_j) for non-basic cells.
#   3. If all d_ij >= 0, the current solution is optimal.
#   4. Otherwise, selects the most negative d_ij as the entering cell, finds a
#      closed alternating horizontal/vertical loop through basic cells, shifts
#      theta = min(allocations at minus positions), and updates the basis.
# =============================================================================
def find_loop(basic, start):
    """Find a closed orthogonal loop through basic cells starting/ending at `start`."""
    cells = basic | {start}

    def search(path, horizontal):
        last = path[-1]
        for c in cells:
            if c == last or c in path[1:]:
                continue
            same = (c[0] == last[0]) if horizontal else (c[1] == last[1])
            if not same:
                continue
            if c == start:
                if len(path) >= 4:
                    return path
                continue
            res = search(path + [c], not horizontal)
            if res:
                return res
        return None

    return search([start], True) or search([start], False)


def modi(cost, alloc):
    m, n = len(cost), len(cost[0])
    x = [[alloc[i][j] for j in range(n)] for i in range(m)]
    iterations = []

    while True:
        basic = {
            (i, j) for i in range(m) for j in range(n) if x[i][j] is not None
        }

        # Solve u_i + v_j = c_ij for basic cells
        u, v = [None] * m, [None] * n
        r0 = max(
            range(m),
            key=lambda i: sum(x[i][j] is not None for j in range(n))
        )
        u[r0] = 0

        changed = True
        while changed:
            changed = False
            for (i, j) in basic:
                if u[i] is not None and v[j] is None:
                    v[j] = cost[i][j] - u[i]
                    changed = True
                elif v[j] is not None and u[i] is None:
                    u[i] = cost[i][j] - v[j]
                    changed = True

        # Opportunity costs for non-basic cells
        delta = [
            [
                None if (i, j) in basic else cost[i][j] - u[i] - v[j]
                for j in range(n)
            ]
            for i in range(m)
        ]
        total = sum(cost[i][j] * x[i][j] for (i, j) in basic)

        it = {
            "x": [r[:] for r in x],
            "u": u,
            "v": v,
            "delta": delta,
            "cost": total,
            "enter": None,
        }
        iterations.append(it)

        # Check for negative opportunity costs
        neg = [
            (delta[i][j], i, j)
            for i in range(m)
            for j in range(n)
            if delta[i][j] is not None and delta[i][j] < 0
        ]
        if not neg:
            break  # Optimal solution reached

        # Shift allocation along closed loop for the most negative d_ij
        _, ei, ej = min(neg)
        loop = find_loop(basic, (ei, ej))
        minus = loop[1::2]
        theta = min(x[i][j] for (i, j) in minus)
        leave = next(c for c in minus if x[c[0]][c[1]] == theta)

        it.update(enter=(ei, ej), loop=loop, theta=theta, leave=leave)

        x[ei][ej] = 0
        for k, (i, j) in enumerate(loop):
            x[i][j] += theta if k % 2 == 0 else -theta
        x[leave[0]][leave[1]] = None

    return x, iterations


# =============================================================================
# BLOCK 5: Formatting Helpers (Indian Numbering & Cell Naming)
# -----------------------------------------------------------------------------
# Formats rupee totals in standard Indian digit grouping (e.g., 14,45,000) and
# formats cell coordinates into readable (Year, Type) labels.
# =============================================================================
def inr(n):
    """Format an integer using Indian digit grouping, e.g. 1445000 -> 14,45,000."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts) + "," + tail


def name(cell, rnames, cnames):
    return f"({rnames[cell[0]]}, {cnames[cell[1]]})"


# =============================================================================
# BLOCK 6: Main Execution - Balance, Solve (VAM + MODI), Cross-Check & Plot
# -----------------------------------------------------------------------------
# Working of this block:
#   1. Balances the transportation table by adding a Dummy row of 1000.
#   2. Converts returns into opportunity losses (100 - return).
#   3. Runs VAM and prints each allocation step.
#   4. Runs MODI to verify optimality (all d_ij >= 0).
#   5. Prints the optimal investment schedule and maximum 4-year net return.
#   6. Cross-checks the result with scipy.optimize.linprog.
#   7. Saves a heatmap of the optimal plan as `practical_1_3_plan.png`.
# =============================================================================
def main():
    print("=" * 70)
    print("PRACTICAL 1.3: INVESTMENT PLANNING (TRANSPORTATION PROBLEM)")
    print("=" * 70)

    # Step 1: Balance the problem with a Dummy row
    R = [r[:] for r in ret]
    rnames = rows[:]
    s = supply[:]
    if sum(demand) > sum(s):
        R.append([0] * len(cols))
        s.append(sum(demand) - sum(s))
        rnames.append("Dummy")

    print(
        f"Total available = {sum(supply)}, "
        f"total maximum investment = {sum(demand)}"
    )
    print(f"Unbalanced -> dummy row (zero return) with {s[-1]} added")
    show_matrix(
        "Net return (paise per rupee), balanced:",
        R, rnames, cols, ("Available", s), ("Max", demand)
    )

    # Step 2: Convert Maximization -> Minimization via Opportunity Loss Matrix
    big = max(max(r) for r in R)
    loss = [[big - v for v in r] for r in R]
    show_matrix(
        f"Opportunity loss matrix (= {big} - return):",
        loss, rnames, cols, ("Available", s), ("Max", demand)
    )

    # Step 3: Initial Basic Feasible Solution via VAM
    alloc, steps = vam(loss, s, demand)
    print("\nVogel's Approximation Method steps:")
    for k, st in enumerate(steps, 1):
        i, j = st["cell"]
        print(
            f"  Step {k}: max penalty {st['penalty']} ({st['line']}), "
            f"allocate {st['qty']} to {name((i, j), rnames, cols)}"
        )

    print("\nInitial allocation (VAM):")
    for i, r in enumerate(alloc):
        print(
            f"  {rnames[i]:<7}"
            + "".join(f"{'-' if v is None else v:>8}" for v in r)
        )

    # Step 4: Optimality Test & Improvement via MODI
    x, its = modi(loss, alloc)
    for k, it in enumerate(its, 1):
        print(f"\nMODI iteration {k}: total loss = {it['cost']}")
        print("  u =", it["u"], "  v =", it["v"])
        print("  Opportunity costs d_ij = c_ij - (u_i + v_j) for non-basic cells:")
        for i, r in enumerate(it["delta"]):
            print(
                f"  {rnames[i]:<7}"
                + "".join(f"{'*' if v is None else v:>8}" for v in r)
            )
        if it["enter"]:
            print(
                f"  Entering cell {name(it['enter'], rnames, cols)}, "
                f"theta = {it['theta']}, leaving cell "
                f"{name(it['leave'], rnames, cols)}"
            )
        else:
            print("  All d_ij >= 0 -> optimal solution")

    # Step 5: Display Optimal Investment Plan & Net Return
    print("\n" + "=" * 70)
    print("OPTIMAL INVESTMENT PLAN (Rs. 000)")
    print("=" * 70)
    total = 0
    for i in range(len(rows)):
        for j in range(len(cols)):
            q = x[i][j] or 0
            if q:
                r = ret[i][j]
                total += q * r
                print(
                    f"  {rows[i]} -> type {cols[j]}: {q:>4} x {r / 100:.2f} "
                    f"= {q * r / 100:>7.1f}"
                )

    for j in range(len(cols)):
        if x[-1][j]:
            print(f"  Unused capacity of type {cols[j]} (dummy): {x[-1][j]}")

    print(
        f"\nMaximum net return = Rs. {total / 100:,.1f} thousand "
        f"= Rs. {inr(total * 10)}"
    )

    # Step 6: Cross-check with scipy.optimize.linprog
    m, n = len(rows), len(cols)
    c_vec = [-ret[i][j] for i in range(m) for j in range(n)]
    A_ub, b_ub = [], []
    for i in range(m):  # Capital available each year
        A_ub.append([1 if k // n == i else 0 for k in range(m * n)])
        b_ub.append(supply[i])
    for j in range(n):  # Maximum investment per type
        A_ub.append([1 if k % n == j else 0 for k in range(m * n)])
        b_ub.append(demand[j])

    res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, method="highs")
    print(
        f"\nCross-check with scipy linprog: maximum net return = "
        f"Rs. {-res.fun / 100:,.1f} thousand"
    )

    # Step 7: Plot Heatmap of Optimal Investment Plan
    X = np.array([[x[i][j] or 0 for j in range(n)] for i in range(m)])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.imshow(X, cmap="Blues", vmin=0, vmax=X.max() * 1.3)

    for i in range(m):
        for j in range(n):
            txt = f"{X[i, j]}\n(@ {ret[i][j] / 100:.2f})" if X[i, j] else "-"
            ax.text(
                j, i, txt, ha="center", va="center", fontsize=9,
                color="white" if X[i, j] > 0.6 * X.max() else "black"
            )

    ax.set_xticks(range(n))
    ax.set_xticklabels([f"Type {c}" for c in cols])
    ax.set_yticks(range(m))
    ax.set_yticklabels(rows)
    ax.set_title("Optimal Investment Plan, Rs. 000 (Practical 1.3)")

    plt.show()
    plt.tight_layout()
    plt.savefig("practical_1_3_plan.png", dpi=200)
    print("\nChart saved as practical_1_3_plan.png")


if __name__ == "__main__":
    main()
