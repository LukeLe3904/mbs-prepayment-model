import numpy as np
import numpy_financial as npf
from prepay_conventions import cpr_to_smm, smm_to_cpr, psa_cpr, create_psa_vector, create_pool_cashflows, calculate_wal, calculate_price

float_tolerance = 1e-9
cent_tolerance = 0.01

# known-answer test: 6% CPR is an SMM of 0.5143% (1 - 0.94^(1/12)), and the conversion round-trips
assert abs(cpr_to_smm(0.06) - 0.0051430) < 1e-7
cpr_grid = np.linspace(0, 0.99, 100)
for i in range(len(cpr_grid)):
    assert abs(smm_to_cpr(cpr_to_smm(cpr_grid[i])) - cpr_grid[i]) < float_tolerance

# PSA test: 100 PSA is 0.2% CPR in month 1, 6% at month 30 and flat after; 200 PSA reaches 6% at month 15
assert abs(psa_cpr(1, 100) - 0.002) < float_tolerance
assert abs(psa_cpr(30, 100) - 0.06) < float_tolerance
assert abs(psa_cpr(200, 100) - 0.06) < float_tolerance
assert abs(psa_cpr(15, 200) - 0.06) < float_tolerance
assert abs(psa_cpr(31, 150) - 0.09) < float_tolerance
# a pool starting 10 months seasoned picks up the curve at month 11
psa_vector = create_psa_vector(psa_speed = 100, n_months = 3, starting_age = 10)
assert abs(psa_vector[0] - 0.022) < float_tolerance

# zero-prepay test: at 0 CPR the pool pays exactly the level-payment schedule, so every month's scheduled principal
# must match numpy_financial.ppmt on the original loan and the pool must be paid off at maturity
pool_balance = 100_000_000
wac = 0.065
term = 360
cashflows = create_pool_cashflows(pool_balance, wac, net_coupon = 0.06, remaining_term = term, cpr_vector = np.zeros(term))
for i in range(len(cashflows)):
    expected_principal = -npf.ppmt(wac / 12, i + 1, term, pool_balance)
    assert abs(cashflows.iloc[i]["Scheduled Principal"] - expected_principal) < cent_tolerance
assert abs(cashflows.iloc[-1]["Ending Balance"]) < cent_tolerance

# conservation test: at any speed, total principal returned equals the starting balance and the balance rolls forward
fast_cashflows = create_pool_cashflows(pool_balance, wac, 0.06, term, create_psa_vector(300, term))
assert abs(fast_cashflows["Total Principal"].sum() - pool_balance) < cent_tolerance
for i in range(1, len(fast_cashflows)):
    assert abs(fast_cashflows.iloc[i]["Beginning Balance"] - fast_cashflows.iloc[i - 1]["Ending Balance"]) < cent_tolerance

# boundary test: 100% CPR in month 1 returns the whole pool in month 1
instant_cashflows = create_pool_cashflows(pool_balance, wac, 0.06, term, np.ones(term))
assert abs(instant_cashflows.iloc[0]["Total Principal"] - pool_balance) < cent_tolerance

# WAL test: a single bullet at month 12 has a WAL of exactly 1 year, and faster PSA speeds always shorten the WAL
assert abs(calculate_wal(instant_cashflows) - 1 / 12) < float_tolerance
previous_wal = 100.0
for psa_speed in [0, 50, 100, 200, 400, 800]:
    wal = calculate_wal(create_pool_cashflows(pool_balance, wac, 0.06, term, create_psa_vector(psa_speed, term)))
    assert wal < previous_wal
    previous_wal = wal

# price test: discounting at the net coupon prices the pool at par at any speed (a par bond is speed-neutral),
# a premium pool (yield below coupon) loses value as speeds rise and a discount pool gains
for psa_speed in [0, 100, 400]:
    speed_cashflows = create_pool_cashflows(pool_balance, wac, 0.06, term, create_psa_vector(psa_speed, term))
    assert abs(calculate_price(speed_cashflows, 0.06, pool_balance) - 100) < 1e-6
slow = create_pool_cashflows(pool_balance, wac, 0.06, term, create_psa_vector(100, term))
fast = create_pool_cashflows(pool_balance, wac, 0.06, term, create_psa_vector(400, term))
assert calculate_price(fast, 0.05, pool_balance) < calculate_price(slow, 0.05, pool_balance)
assert calculate_price(fast, 0.07, pool_balance) > calculate_price(slow, 0.07, pool_balance)

# invalid-input test: a net coupon above the WAC and a short CPR vector must both raise
for bad_inputs in [(0.07, np.zeros(term)), (0.06, np.zeros(10))]:
    try:
        create_pool_cashflows(pool_balance, wac, bad_inputs[0], term, bad_inputs[1])
        raise AssertionError("expected a ValueError")
    except ValueError:
        pass

print("All 9 tests passed")
