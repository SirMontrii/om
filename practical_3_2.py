"""
===============================================================================
PRACTICAL 3.2: Public Telephone Booth Queueing Model (M/M/1 Queue)
Subject: Optimization Methods
===============================================================================

PROBLEM STATEMENT:
The rate of arrival of customers at a public telephone booth follows a Poisson
distribution, with an average time of 10 minutes between one customer and the
next. The duration of a phone call is assumed to follow an exponential
distribution, with a mean time of 3 minutes.

Questions:
  (a) What is the probability that a person arriving at the booth will have to wait?
  (b) What is the average length of the non-empty queues that form from time to time?
  (c) The Mahanagar Telephone Nigam Ltd. (MTNL) will install a second booth when
      it is convinced that the customers would expect waiting for at least 3 minutes
      for their turn to make a call. By how much should the flow of customers
      increase in order to justify a second booth?
  (d) Estimate the fraction of a day that the phone will be in use.

REQUIRED LIBRARIES:
  # No external pip install required (uses standard Python only)
===============================================================================
"""

# =============================================================================
# BLOCK 1: Define Input Parameters & Compute Arrival / Service Rates
# -----------------------------------------------------------------------------
# Converts mean inter-arrival time (10 min) and mean call duration (3 min)
# into hourly rates:
#   - arrival_rate (lambda) = 60 / 10 = 6 customers/hour
#   - service_rate (mu)     = 60 / 3  = 20 customers/hour
# Validates the M/M/1 stability condition (lambda < mu) and calculates server
# utilisation (traffic intensity) rho = lambda / mu.
# =============================================================================
mean_interarrival_minutes = 10
mean_service_minutes = 3

arrival_rate = 60 / mean_interarrival_minutes  # lambda (customers/hour)
service_rate = 60 / mean_service_minutes       # mu (customers/hour)

if arrival_rate >= service_rate:
    raise ValueError("The M/M/1 system is not stable because arrival rate >= service rate.")

rho = arrival_rate / service_rate              # Traffic intensity (utilisation)


# =============================================================================
# BLOCK 2: Part (a) - Probability That an Arriving Customer Has to Wait
# -----------------------------------------------------------------------------
# In an M/M/1 queue, a customer waits if and only if the booth is busy upon
# arrival. By PASTA (Poisson Arrivals See Time Averages), this probability
# equals the server utilisation: P(wait) = 1 - P0 = rho.
# =============================================================================
probability_of_waiting = rho


# =============================================================================
# BLOCK 3: Part (b) - Average Length of Non-Empty Queues
# -----------------------------------------------------------------------------
# Working of this block:
#   - Unconditional average queue length: Lq = rho^2 / (1 - rho)
#   - Probability that a queue exists (at least 2 customers in system, i.e.,
#     1 in service and >= 1 waiting): P(Lq > 0) = rho^2
#   - Conditional average length of a non-empty queue:
#       E[Lq | Lq > 0] = Lq / P(Lq > 0) = 1 / (1 - rho)
# =============================================================================
Lq = rho**2 / (1 - rho)
probability_queue_nonempty = rho**2
average_nonempty_queue_length = Lq / probability_queue_nonempty


# =============================================================================
# BLOCK 4: Part (c) - Required Increase in Customer Flow for Wq = 3 Minutes
# -----------------------------------------------------------------------------
# In an M/M/1 queue, mean waiting time in queue is:
#     Wq = lambda_new / (mu * (mu - lambda_new))
# Solving for lambda_new when Wq = 3 minutes (= 3/60 hours):
#     lambda_new = (Wq * mu^2) / (1 + Wq * mu)
# Computes the required arrival rate, absolute flow increase, percentage
# increase, and the corresponding new mean inter-arrival time.
# =============================================================================
target_wait_hours = 3 / 60  # 3 minutes expressed in hours

required_arrival_rate = (
    target_wait_hours * service_rate**2
    / (1 + target_wait_hours * service_rate)
)

flow_increase = required_arrival_rate - arrival_rate
percentage_increase = (flow_increase / arrival_rate) * 100
new_mean_interarrival_minutes = 60 / required_arrival_rate


# =============================================================================
# BLOCK 5: Part (d) - Fraction of a Day the Phone Is in Use
# -----------------------------------------------------------------------------
# The long-run fraction of time the telephone booth is busy equals the traffic
# intensity rho = lambda / mu.
# =============================================================================
fraction_of_day_in_use = rho


# =============================================================================
# BLOCK 6: Display Formatted Results
# -----------------------------------------------------------------------------
# Prints all computed M/M/1 queueing metrics clearly for parts (a) through (d).
# =============================================================================
print("=" * 60)
print("PRACTICAL 3.2: TELEPHONE BOOTH QUEUEING MODEL (M/M/1)")
print("=" * 60)
print(f"Arrival rate (lambda) : {arrival_rate:.2f} customers/hour")
print(f"Service rate (mu)     : {service_rate:.2f} customers/hour")

print("\n(a) Probability that an arriving customer has to wait:")
print(f"    {probability_of_waiting:.4f} ({probability_of_waiting * 100:.2f}%)")

print("\n(b) Average length of a non-empty queue:")
print(f"    Unconditional average queue length (Lq) : {Lq:.4f}")
print(f"    Probability queue is non-empty          : {probability_queue_nonempty:.4f}")
print(f"    Conditional average length (non-empty)  : {average_nonempty_queue_length:.4f} customers")

print("\n(c) Customer-flow increase needed for Wq = 3 minutes:")
print(f"    Required arrival rate      : {required_arrival_rate:.2f} customers/hour")
print(f"    Increase in flow           : {flow_increase:.2f} customers/hour")
print(f"    Percentage increase        : {percentage_increase:.2f}%")
print(f"    New mean inter-arrival time: {new_mean_interarrival_minutes:.2f} minutes")

print("\n(d) Fraction of the day the telephone is in use:")
print(f"    {fraction_of_day_in_use:.4f} ({fraction_of_day_in_use * 100:.2f}%)")
