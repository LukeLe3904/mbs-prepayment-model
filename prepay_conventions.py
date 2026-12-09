import numpy as np
import pandas as pd

# market conventions for quoting prepayment speeds and the pass-through cash flow engine
# everything in this file is closed form, so each function can be checked against a hand calculation

# convert an annual prepayment rate (CPR) into the monthly rate (SMM) that compounds to it over 12 months:
# (1 - SMM)^12 = 1 - CPR  ==>  SMM = 1 - (1 - CPR)^(1/12)
def cpr_to_smm(cpr):
    return 1 - (1 - cpr)**(1 / 12)

# inverse of cpr_to_smm: CPR = 1 - (1 - SMM)^12
def smm_to_cpr(smm):
    return 1 - (1 - smm)**12

# PSA standard prepayment curve: at 100% PSA the CPR starts at 0.2% in month 1, rises by 0.2% a month
# and levels off at 6% from month 30 on. A speed of 200 PSA is twice that curve at every age.
# loan_age is the number of months since origination (1 = first payment month)
def psa_cpr(loan_age, psa_speed):
    if loan_age < 1:
        raise ValueError("Loan age must be at least 1")
    if psa_speed < 0:
        raise ValueError("PSA speed cannot be negative")

    if loan_age <= 30:
        base_cpr = 0.06 * loan_age / 30
    else:
        base_cpr = 0.06

    # cap at 100% so very high speeds cannot produce a CPR above 1
    return min(base_cpr * psa_speed / 100, 1.0)

# build a CPR vector (one value per month) for a pool that is already starting_age months seasoned
def create_psa_vector(psa_speed, n_months, starting_age = 0):
    cpr_vector = []
    for month in range(1, n_months + 1):
        cpr_vector.append(psa_cpr(starting_age + month, psa_speed))
    return np.array(cpr_vector)

# create a pass-through cash flow table for a pool of fixed-rate mortgages given a CPR for every month
# wac is the weighted average coupon the borrowers pay, net_coupon is what the investor receives
# (wac minus servicing and guarantee fees), remaining_term is in months
# each month: the borrower pays the level payment re-computed on the current balance over the remaining term,
# then a fraction SMM of the balance left after scheduled principal prepays in full
def create_pool_cashflows(pool_balance, wac, net_coupon, remaining_term, cpr_vector):

    # check for invalid inputs
    if pool_balance <= 0:
        raise ValueError("Pool balance must be greater than 0")
    if wac < 0 or net_coupon < 0:
        raise ValueError("Coupons cannot be negative")
    if net_coupon > wac:
        raise ValueError("Net coupon cannot exceed the WAC")
    if remaining_term <= 0:
        raise ValueError("Remaining term must be greater than 0")
    if len(cpr_vector) < remaining_term:
        raise ValueError("CPR vector must have at least one value for every remaining month")

    monthly_rate = wac / 12
    beginning_balance = pool_balance
    cashflows = []

    for month in range(1, remaining_term + 1):
        months_left = remaining_term - month + 1

        # level payment that pays off the current balance over the months left (re-amortized every month,
        # which is what a pool of loans does once some of them have prepaid)
        if monthly_rate == 0:
            scheduled_payment = beginning_balance / months_left
        else:
            scheduled_payment = beginning_balance * monthly_rate / (1 - (1 + monthly_rate)**(-months_left))

        gross_interest = beginning_balance * monthly_rate
        net_interest = beginning_balance * net_coupon / 12
        scheduled_principal = scheduled_payment - gross_interest

        # prepayment applies to the balance left after the scheduled principal is paid
        smm = cpr_to_smm(cpr_vector[month - 1])
        prepayment = smm * (beginning_balance - scheduled_principal)

        total_principal = scheduled_principal + prepayment
        ending_balance = beginning_balance - total_principal

        cashflows.append({
            "Month": month,
            "Beginning Balance": beginning_balance,
            "CPR": cpr_vector[month - 1],
            "SMM": smm,
            "Scheduled Principal": scheduled_principal,
            "Prepayment": prepayment,
            "Total Principal": total_principal,
            "Net Interest": net_interest,
            "Investor Cash Flow": total_principal + net_interest,
            "Ending Balance": ending_balance
        })

        beginning_balance = ending_balance

    return pd.DataFrame(cashflows)

# weighted average life in years: the average time until each dollar of principal is returned
# WAL = sum(t * principal_t) / sum(principal_t) / 12
def calculate_wal(cashflows):
    weighted_time = 0.0
    total_principal = 0.0
    for i in range(len(cashflows)):
        row = cashflows.iloc[i]
        weighted_time += row["Month"] * row["Total Principal"]
        total_principal += row["Total Principal"]
    return weighted_time / total_principal / 12

# price of the cash flows per 100 of starting balance, discounting every cash flow at a flat annual yield
# (monthly compounding). Used to show how prepayment speed changes the value of a premium or discount pool
def calculate_price(cashflows, annual_yield, pool_balance):
    monthly_yield = annual_yield / 12
    present_value = 0.0
    for i in range(len(cashflows)):
        row = cashflows.iloc[i]
        present_value += row["Investor Cash Flow"] / (1 + monthly_yield)**row["Month"]
    return present_value / pool_balance * 100
