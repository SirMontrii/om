"""
===============================================================================
PRACTICAL 2.2: Job Sequencing on Two Machines using Johnson's Rule
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
Six jobs go first over Machine I (A) and then over Machine II (B). The order
of completion of jobs has no significance. The following table gives the
machine times in hours for six jobs and the two machines:

  Job No.       | 1 | 2 | 3 | 4 | 5 | 6
  --------------|---|---|---|---|---|---
  Machine I (A) | 5 | 9 | 4 | 7 | 8 | 6
  Machine II(B) | 7 | 4 | 8 | 3 | 9 | 5

Tasks:
  1. Find the optimal sequence of jobs using Johnson's Rule (filling from the
     left for Machine I / A and from the right for Machine II / B).
  2. Find the minimum total elapsed time and idle times on both machines.
  3. Draw the single-row Johnson's sequence chart (Machine A on left,
     Machine B on right).

REQUIRED LIBRARIES (run in terminal if not already installed):
  # pip install matplotlib
===============================================================================
"""

# =============================================================================
# BLOCK 1: Import Libraries and Configure Plotting Backend
# -----------------------------------------------------------------------------
# - matplotlib: Draws the single-row Johnson's sequence chart with Machine I (A)
#   on the left and Machine II (B) on the right.
#   ("Agg" backend saves the plot cleanly to PNG without needing a GUI.)
# =============================================================================
import matplotlib
# matplotlib.use("Agg")  # Remove this line & add plt.show() if you want a popup window
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# =============================================================================
# BLOCK 2: Define Problem Data
# -----------------------------------------------------------------------------
# Stores the 6 jobs and their processing times (in hours) on Machine I (A)
# and Machine II (B).
# =============================================================================
jobs = [1, 2, 3, 4, 5, 6]
m1 = {1: 5, 2: 9, 3: 4, 4: 7, 5: 8, 6: 6}  # Machine I (A) times in hours
m2 = {1: 7, 2: 4, 3: 8, 4: 3, 5: 9, 6: 5}  # Machine II (B) times in hours


# =============================================================================
# BLOCK 3: Johnson's Rule (Step-by-Step: Machine A -> Left, Machine B -> Right)
# -----------------------------------------------------------------------------
# Working of this block:
#   1. Creates an empty sequence strip with `n` slots (left pointer = 0,
#      right pointer = n - 1).
#   2. Repeatedly finds the smallest processing time among all remaining jobs
#      across both Machine I (A) and Machine II (B).
#   3. If the minimum time occurs on Machine I (A), places that job at the
#      LEFTMOST empty slot and moves `left` one step right.
#   4. If the minimum time occurs on Machine II (B), places that job at the
#      RIGHTMOST empty slot and moves `right` one step left.
#   5. Records each step so both the console output and the chart show the
#      exact order in which slots were filled.
# =============================================================================
n = len(jobs)
sequence = [None] * n
remaining = set(jobs)
left, right = 0, n - 1
steps = []

print("=" * 66)
print("PRACTICAL 2.2: JOB SEQUENCING (JOHNSON'S RULE - STEP BY STEP)")
print("=" * 66)

step_num = 1
while remaining:
    # Build candidates as (time, machine_priority, job_id, machine_label)
    # machine_priority: 0 for Machine I (A), 1 for Machine II (B)
    candidates = []
    for j in sorted(remaining):
        candidates.append((m1[j], 0, j, "A"))
        candidates.append((m2[j], 1, j, "B"))

    min_time, _, chosen_job, machine = min(candidates)

    if machine == "A":
        slot = left
        sequence[slot] = chosen_job
        left += 1
        side = "Left (Machine A)"
    else:
        slot = right
        sequence[slot] = chosen_job
        right -= 1
        side = "Right (Machine B)"

    remaining.remove(chosen_job)
    steps.append((step_num, chosen_job, machine, min_time, slot))

    strip_display = " | ".join(str(x) if x is not None else "_" for x in sequence)
    print(
        f"Step {step_num}: Min time = {min_time} (Job {chosen_job} on Machine {machine}) "
        f"-> Place at {side:<17} => [ {strip_display} ]"
    )
    step_num += 1

print("\nOptimal Sequence:", " -> ".join(f"J{j}" for j in sequence))


# =============================================================================
# BLOCK 4: Build In-Out Schedule Table & Compute Elapsed / Idle Times
# -----------------------------------------------------------------------------
# Working of this block:
#   - Machine I (A) processes jobs continuously starting at t = 0.
#   - Machine II (B) starts job j at max(M1_out of job j, M2_out of previous job).
#   - Total elapsed time = finish time of the last job on Machine II (B).
#   - Idle time = Total elapsed time - Sum of processing times on that machine.
# =============================================================================
def build_schedule(seq):
    t1 = t2 = 0
    table = []
    for j in seq:
        in1, out1 = t1, t1 + m1[j]
        in2 = max(out1, t2)
        out2 = in2 + m2[j]
        table.append((j, in1, out1, in2, out2))
        t1, t2 = out1, out2
    return table


table = build_schedule(sequence)

print("\nIn-Out Table (in hours):")
print(f"{'Job':>4} {'M1(A) in':>10} {'M1(A) out':>11} {'M2(B) in':>10} {'M2(B) out':>11}")
print("-" * 50)
for j, a, b, c, d in table:
    print(f"{j:>4} {a:>10} {b:>11} {c:>10} {d:>11}")

total_time = table[-1][4]
idle_a = total_time - sum(m1.values())
idle_b = total_time - sum(m2.values())

print("\nMinimum Total Elapsed Time :", total_time, "hours")
print("Idle Time on Machine I (A) :", idle_a, "hours")
print("Idle Time on Machine II (B):", idle_b, "hours")


# =============================================================================
# BLOCK 5: Plot Single-Row Johnson's Sequence Chart (Machine A Left, B Right)
# -----------------------------------------------------------------------------
# Draws a single horizontal strip of 6 boxes matching the textbook/classroom
# layout:
#   - "Machine A (I)" labeled on the LEFT (blue boxes filled left-to-right).
#   - "Machine B (II)" labeled on the RIGHT (orange boxes filled right-to-left).
#   - Each box shows the Job number, the step it was placed, and its min time.
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 3.2))

# Map each slot index to its placement info
slot_info = {slot: (s_num, job, mach, t_val) for (s_num, job, mach, t_val, slot) in steps}

for idx in range(n):
    s_num, job, mach, t_val = slot_info[idx]
    face_color = "#D9E8FB" if mach == "A" else "#FDE5D2"
    edge_color = "#1F5AA6" if mach == "A" else "#C55A11"

    rect = patches.Rectangle(
        (idx, 0.35), 1, 0.65,
        facecolor=face_color, edgecolor=edge_color, linewidth=2
    )
    ax.add_patch(rect)

    # Job label in the center of the box
    ax.text(
        idx + 0.5, 0.72, f"Job {job}",
        ha="center", va="center", fontsize=13, fontweight="bold", color="black"
    )
    # Step & reason below the job label
    ax.text(
        idx + 0.5, 0.48, f"Step {s_num} (M{mach}={t_val})",
        ha="center", va="center", fontsize=8.5, color="#333333"
    )

# Label Machine A on the left and Machine B on the right
ax.text(
    -0.15, 0.675, "Machine A\n(Machine I)\nFill Left ->",
    ha="right", va="center", fontsize=10, fontweight="bold", color="#1F5AA6"
)
ax.text(
    n + 0.15, 0.675, "Machine B\n(Machine II)\n<- Fill Right",
    ha="left", va="center", fontsize=10, fontweight="bold", color="#C55A11"
)

ax.set_xlim(-1.4, n + 1.4)
ax.set_ylim(0.1, 1.25)
ax.axis("off")
ax.set_title(
    f"Johnson's Rule Sequence Chart: {' -> '.join(f'J{j}' for j in sequence)} "
    f"(Total Elapsed Time = {total_time} hrs)",
    fontsize=12, fontweight="bold", pad=10
)

plt.show()
plt.tight_layout()
plt.savefig("practical_2_2_johnson_chart.png", dpi=200)
print("\nChart saved as practical_2_2_johnson_chart.png")