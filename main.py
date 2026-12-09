import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepay_conventions import create_psa_vector, create_pool_cashflows, calculate_wal, calculate_price
from prepay_model import (true_coefficients, create_rate_path, create_synthetic_loan_tape, simulate_prepayments,
                          fit_prepayment_model, create_s_curve_table, project_pool_cpr)
from backtest import run_backtest

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# set use_freddie_data to True once the Freddie Mac sample files and the FRED PMMS csv are in the data folder
use_freddie_data = False
freddie_origination_files = ["data/sample_orig_2018.txt", "data/sample_orig_2019.txt", "data/sample_orig_2020.txt"]
freddie_performance_files = ["data/sample_perf_2018.txt", "data/sample_perf_2019.txt", "data/sample_perf_2020.txt"]
pmms_file = "data/MORTGAGE30US.csv"

# ---------------------------------------------------------------------------------------------------------------
# 1. conventions: a 6.0% pass-through on 6.65% mortgages (deck slide 8: 0.25% servicing + 0.40% guarantee fee)
# ---------------------------------------------------------------------------------------------------------------
print("=" * 100)
print("1. Pass-through cash flows at different PSA speeds ($100m, 6.65% WAC, 6.0% net coupon, 360 months)")
print("=" * 100)

pool_balance = 100_000_000
psa_rows = []
for psa_speed in [0, 100, 200, 400, 800]:
    cashflows = create_pool_cashflows(pool_balance, 0.0665, 0.06, 360, create_psa_vector(psa_speed, 360))
    psa_rows.append({
        "PSA": psa_speed,
        "WAL (Years)": calculate_wal(cashflows),
        "Price At 5% Yield": calculate_price(cashflows, 0.05, pool_balance),
        "Price At 6% Yield": calculate_price(cashflows, 0.06, pool_balance),
        "Price At 7% Yield": calculate_price(cashflows, 0.07, pool_balance)
    })
print(pd.DataFrame(psa_rows).round(2).to_string(index = False))
print("Faster speeds shorten the WAL. A premium bond (5% yield) loses value as speeds rise, a discount bond (7%) gains,")
print("and at a 6% yield the bond is at par whatever the speed.")

# ---------------------------------------------------------------------------------------------------------------
# 2. data: either the synthetic tape (known true coefficients) or the Freddie Mac panel
# ---------------------------------------------------------------------------------------------------------------
print()
print("=" * 100)
print("2. Loan-month panel")
print("=" * 100)

if use_freddie_data:
    from freddie_loader import build_freddie_panel
    panel = build_freddie_panel(freddie_origination_files, freddie_performance_files, pmms_file, max_loans = 30_000)
    last_training_period = 202112
    pmms = pd.read_csv(pmms_file)
    rate_history = None
else:
    # 12 years of monthly rates; loans originate in the first 10 years and are followed to the end of year 12
    rate_path = create_rate_path(144, seed = 0)
    loan_tape = create_synthetic_loan_tape(4000, rate_path, last_origination_period = 120, seed = 0)
    panel = simulate_prepayments(loan_tape, rate_path, seed = 1)
    # train on years 1-9, test on years 10-12 (the market rate moves between about 5.8% and 7.3% in the test years)
    last_training_period = 108
    rate_history = rate_path

print(f"Loans: {panel['Loan ID'].nunique():,}   Loan-months: {len(panel):,}   Prepayments: {int(panel['Prepaid'].sum()):,}")
print(f"Training periods: up to {last_training_period}   Test periods: after {last_training_period}")

# ---------------------------------------------------------------------------------------------------------------
# 3. fit on the full panel and compare with the true coefficients (synthetic data only)
# ---------------------------------------------------------------------------------------------------------------
print()
print("=" * 100)
print("3. Fitted coefficients (full panel)")
print("=" * 100)

full_model = fit_prepayment_model(panel)
coefficient_rows = []
for name in full_model.params.index:
    row = {"Feature": name, "Fitted": full_model.params[name], "Std Error": full_model.bse[name]}
    if not use_freddie_data:
        row["True"] = true_coefficients[name]
        row["Z Score"] = (full_model.params[name] - true_coefficients[name]) / full_model.bse[name]
    coefficient_rows.append(row)
print(pd.DataFrame(coefficient_rows).round(3).to_string(index = False))

# ---------------------------------------------------------------------------------------------------------------
# 4. out-of-sample backtest against the benchmarks
# ---------------------------------------------------------------------------------------------------------------
print()
print("=" * 100)
print("4. Out-of-sample backtest (fit on training periods, predict test periods)")
print("=" * 100)

monthly, metrics, test, train_model = run_backtest(panel, last_training_period)
print(metrics.round(4).to_string(index = False))
print()
print("Monthly pool CPR in the test periods (every 3rd month):")
print((monthly * 100).round(1).iloc[::3].to_string())

fig, ax = plt.subplots(figsize = (10, 5))
ax.plot(monthly.index, monthly["Actual CPR"] * 100, color = "black", linewidth = 2, label = "Actual")
for column in monthly.columns:
    if column != "Actual CPR":
        ax.plot(monthly.index, monthly[column] * 100, linewidth = 1.5, label = column.replace(" CPR", ""))
ax.set_xlabel("Period")
ax.set_ylabel("Pool CPR (%)")
ax.set_title("Out-of-sample pool CPR: model vs benchmarks")
ax.legend()
ax.grid(alpha = 0.3)
fig.tight_layout()
fig.savefig("backtest_cpr.png", dpi = 120)
plt.close(fig)

# ---------------------------------------------------------------------------------------------------------------
# 5. S-curve on the test periods
# ---------------------------------------------------------------------------------------------------------------
print()
print("=" * 100)
print("5. S-curve: CPR by rate incentive, test periods")
print("=" * 100)

s_curve = create_s_curve_table(test, ["Model SMM", "Constant SMM", "PSA SMM"])
print(s_curve.round(3).to_string(index = False))

fig, ax = plt.subplots(figsize = (10, 5))
bucket_positions = np.arange(len(s_curve))
ax.plot(bucket_positions, s_curve["Actual CPR"] * 100, "o-", color = "black", linewidth = 2, label = "Actual")
ax.plot(bucket_positions, s_curve["Model CPR"] * 100, "s--", label = "Model")
ax.plot(bucket_positions, s_curve["PSA CPR"] * 100, ":", label = "Fitted PSA")
ax.plot(bucket_positions, s_curve["Constant CPR"] * 100, ":", label = "Constant CPR")
ax.set_xticks(bucket_positions)
ax.set_xticklabels(s_curve["Incentive Bucket"], rotation = 45, ha = "right")
ax.set_xlabel("Rate incentive (note rate - market rate, percentage points)")
ax.set_ylabel("CPR (%)")
ax.set_title("S-curve, out of sample")
ax.legend()
ax.grid(alpha = 0.3)
fig.tight_layout()
fig.savefig("s_curve.png", dpi = 120)
plt.close(fig)

# ---------------------------------------------------------------------------------------------------------------
# 6. prepayment risk: project the surviving pool under parallel rate shifts and value it
# ---------------------------------------------------------------------------------------------------------------
if not use_freddie_data:
    print()
    print("=" * 100)
    print("6. Prepayment risk: surviving pool under parallel rate shifts")
    print("=" * 100)

    last_period = int(panel["Period"].max())
    active = panel[(panel["Period"] == last_period) & (panel["Prepaid"] == 0)].reset_index(drop = True)
    # the pool going forward: balances after this month's scheduled principal, one month older
    active["Beginning Balance"] = active["Scheduled Balance"]
    active["Loan Age"] = active["Loan Age"] + 1

    surviving_balance = active["Beginning Balance"].sum()
    wac = (active["Note Rate"] * active["Beginning Balance"]).sum() / surviving_balance
    net_coupon = wac - 0.0065
    # weighted average remaining term, in months
    remaining_term = int(round(((360 - active["Loan Age"] + 1) * active["Beginning Balance"]).sum() / surviving_balance))
    start_calendar_month = last_period % 12 + 1
    base_yield = net_coupon
    projection_months = 120

    print(f"Pool: {len(active):,} loans, ${surviving_balance / 1e6:,.1f}m, WAC {wac:.2%}, net coupon {net_coupon:.2%}, "
          f"remaining term {remaining_term} months, current mortgage rate {rate_path[-1]:.2%}")

    # model CPR for the first 10 years of each scenario, then held at the year-10 level
    scenario_results = {}
    for shift_bp in [-200, -100, -50, 0, 50, 100, 200]:
        rate_scenario = np.full(projection_months, rate_path[-1] + shift_bp / 10_000)
        projected_cpr = project_pool_cpr(full_model.params, active, rate_scenario, rate_history, start_calendar_month)
        cpr_vector = np.concatenate([projected_cpr, np.full(remaining_term, projected_cpr[-1])])[:remaining_term]
        cashflows = create_pool_cashflows(surviving_balance, wac, net_coupon, remaining_term, cpr_vector)
        scenario_results[shift_bp] = {"CPR": projected_cpr, "Cash Flows": cashflows}

    # base-case cash flows held fixed, priced at every yield: a bond whose cash flows do not respond to rates
    base_cashflows = scenario_results[0]["Cash Flows"]

    risk_rows = []
    for shift_bp in scenario_results:
        cashflows = scenario_results[shift_bp]["Cash Flows"]
        scenario_yield = base_yield + shift_bp / 10_000
        risk_rows.append({
            "Rate Shift (bp)": shift_bp,
            "Year 1 CPR": scenario_results[shift_bp]["CPR"][:12].mean(),
            "WAL (Years)": calculate_wal(cashflows),
            "MBS Price": calculate_price(cashflows, scenario_yield, surviving_balance),
            "Fixed Cash Flow Price": calculate_price(base_cashflows, scenario_yield, surviving_balance)
        })
    risk_table = pd.DataFrame(risk_rows)
    print(risk_table.round(3).to_string(index = False))

    # effective duration and convexity from the +/-100bp prices:
    #     duration = (P(-) - P(+)) / (2 * P0 * dy)     convexity = (P(+) + P(-) - 2 * P0) / (P0 * dy^2)
    shift = 0.01
    for price_column in ["MBS Price", "Fixed Cash Flow Price"]:
        price_down = risk_table[risk_table["Rate Shift (bp)"] == -100].iloc[0][price_column]
        price_base = risk_table[risk_table["Rate Shift (bp)"] == 0].iloc[0][price_column]
        price_up = risk_table[risk_table["Rate Shift (bp)"] == 100].iloc[0][price_column]
        duration = (price_down - price_up) / (2 * price_base * shift)
        convexity = (price_up + price_down - 2 * price_base) / (price_base * shift**2)
        print(f"{price_column:22s} effective duration {duration:5.2f}   effective convexity {convexity:7.2f}")
    print("Prepayments shorten the MBS when rates fall and extend it when they rise, so its price gains less in a rally")
    print("and loses more in a sell-off than the same cash flows held fixed: negative convexity (deck slides 11 and 14).")

    fig, ax = plt.subplots(figsize = (10, 5))
    for shift_bp in [-100, 0, 100]:
        ax.plot(np.arange(1, projection_months + 1), scenario_results[shift_bp]["CPR"] * 100, label = f"{shift_bp:+d}bp")
    ax.set_xlabel("Months ahead")
    ax.set_ylabel("Projected pool CPR (%)")
    ax.set_title("Projected CPR of the surviving pool under parallel rate shifts")
    ax.legend()
    ax.grid(alpha = 0.3)
    fig.tight_layout()
    fig.savefig("rate_scenarios.png", dpi = 120)
    plt.close(fig)

print()
print("Charts written: backtest_cpr.png, s_curve.png" + ("" if use_freddie_data else ", rate_scenarios.png"))
