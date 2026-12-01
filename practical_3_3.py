"""
===============================================================================
PRACTICAL 3.3: EOQ Inventory Model with Planned Backordering (Shortages)
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
A dealer supplies you the following information with regard to a product dealt
in by her:
  - Annual demand (D)         : 10,000 units
  - Ordering cost (Co)        : Rs. 10 per order
  - Unit price (P)            : Rs. 20 per unit
  - Inventory carrying cost   : 20% of the value of inventory per year
  - Annual backordering cost  : 25% of the value of inventory per year

The dealer is considering the possibility of allowing some back order
(stock-out) to occur.

Questions:
  (a) What should be the optimum number of units of the product he should buy
      in one lot?
  (b) What quantity of the product should be allowed to be back-ordered, if any?
  (c) What would be the maximum quantity of inventory at any time of the year?
  (d) Would you recommend allowing back-ordering? If so, what would be the
      annual cost saving by adopting the policy of back-ordering?

REQUIRED LIBRARIES:
  # No external pip install required (uses standard Python 'math' module only)
===============================================================================
"""

# =============================================================================
# BLOCK 1: Import Standard Library & Define Given Data
# -----------------------------------------------------------------------------
# Stores annual demand, ordering cost per order, unit price, carrying rate,
# and backorder rate, then computes annual holding cost (Ch) and backorder
# cost (Cb) per unit per year.
# =============================================================================
import math

annual_demand = 10000    # D: units per year
ordering_cost = 10       # Co: Rs. per order
unit_price = 20          # P: Rs. per unit
holding_rate = 0.20      # 20% of unit value per year
backorder_rate = 0.25    # 25% of unit value per year

# Annual costs per unit
holding_cost = holding_rate * unit_price        # Ch = Rs. 4.00 / unit / year
backorder_cost = backorder_rate * unit_price    # Cb = Rs. 5.00 / unit / year


# =============================================================================
# BLOCK 2: Parts (a), (b), (c) - EOQ Model with Planned Shortages
# -----------------------------------------------------------------------------
# Formulas:
#   - Optimal order quantity:
#       Q* = sqrt( (2 * Co * D * (Ch + Cb)) / (Ch * Cb) )
#   - Maximum on-hand inventory:
#       I_max = Q* * Cb / (Ch + Cb)
#   - Maximum backorder (shortage) quantity:
#       B_max = Q* * Ch / (Ch + Cb)
# =============================================================================
order_quantity = math.sqrt(
    (2 * ordering_cost * annual_demand * (holding_cost + backorder_cost))
    / (holding_cost * backorder_cost)
)

maximum_inventory = order_quantity * backorder_cost / (holding_cost + backorder_cost)
maximum_backorder = order_quantity * holding_cost / (holding_cost + backorder_cost)


# =============================================================================
# BLOCK 3: Annual Relevant Costs WITH Backordering
# -----------------------------------------------------------------------------
# Calculates the three relevant annual cost components under planned shortages:
#   - Ordering cost  = Co * D / Q*
#   - Holding cost   = Ch * (I_max^2) / (2 * Q*)
#   - Shortage cost  = Cb * (B_max^2) / (2 * Q*)
# (Purchase cost D * P is identical in both policies and does not affect savings.)
# =============================================================================
annual_ordering_cost = ordering_cost * annual_demand / order_quantity
annual_holding_cost = holding_cost * (maximum_inventory**2) / (2 * order_quantity)
annual_shortage_cost = backorder_cost * (maximum_backorder**2) / (2 * order_quantity)

total_cost_with_backordering = (
    annual_ordering_cost + annual_holding_cost + annual_shortage_cost
)


# =============================================================================
# BLOCK 4: Part (d) - Baseline EOQ WITHOUT Backordering & Annual Cost Saving
# -----------------------------------------------------------------------------
# Computes the standard EOQ without shortages:
#   - Q_no_bo = sqrt( 2 * Co * D / Ch )
#   - Total relevant cost = (Co * D / Q_no_bo) + (Ch * Q_no_bo / 2)
# Compares both total relevant costs to find the annual cost saving.
# =============================================================================
order_quantity_without_backorder = math.sqrt(
    2 * ordering_cost * annual_demand / holding_cost
)

total_cost_without_backordering = (
    ordering_cost * annual_demand / order_quantity_without_backorder
    + holding_cost * order_quantity_without_backorder / 2
)

annual_saving = total_cost_without_backordering - total_cost_with_backordering


# =============================================================================
# BLOCK 5: Display Formatted Results & Recommendation
# -----------------------------------------------------------------------------
# Prints all computed inventory quantities, cost breakdowns, and the final
# policy decision for parts (a) through (d).
# =============================================================================
print("=" * 62)
print("PRACTICAL 3.3: EOQ MODEL WITH PLANNED BACKORDERING")
print("=" * 62)
print(f"Annual holding cost per unit (Ch)   : Rs. {holding_cost:.2f}")
print(f"Annual backorder cost per unit (Cb) : Rs. {backorder_cost:.2f}")
print(f"(a) Optimal order quantity (Q*)     : {order_quantity:.2f} units")
print(f"(b) Maximum backorder quantity      : {maximum_backorder:.2f} units")
print(f"(c) Maximum inventory quantity      : {maximum_inventory:.2f} units")

print("\nANNUAL RELEVANT COST WITH BACKORDERING")
print(f"  Ordering cost       : Rs. {annual_ordering_cost:.2f}")
print(f"  Holding cost        : Rs. {annual_holding_cost:.2f}")
print(f"  Backorder cost      : Rs. {annual_shortage_cost:.2f}")
print(f"  Total relevant cost : Rs. {total_cost_with_backordering:.2f}")

print("\nWITHOUT BACKORDERING (STANDARD EOQ)")
print(f"  EOQ                 : {order_quantity_without_backorder:.2f} units")
print(f"  Total relevant cost : Rs. {total_cost_without_backordering:.2f}")

print("\n(d) DECISION")
print(f"  Annual cost saving from backordering: Rs. {annual_saving:.2f}")
if annual_saving > 0:
    print("  Recommendation: Backordering is recommended on the basis of relevant annual cost.")
else:
    print("  Recommendation: Backordering is not recommended on the basis of relevant annual cost.")
