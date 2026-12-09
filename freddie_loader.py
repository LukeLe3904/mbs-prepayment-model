import numpy as np
import pandas as pd
from prepay_model import calculate_features, feature_columns

# loader for the Freddie Mac Single-Family Loan-Level Dataset (sample files) and the Freddie Mac PMMS 30-year rate
# turns the raw files into the same loan-month panel that simulate_prepayments produces, so every other function
# (fit, backtest, S-curve, projection) runs on real data unchanged
#
# files you download yourself (both free):
#   sample_orig_YYYY.txt and sample_perf_YYYY.txt from freddiemac.com (Single-Family Loan-Level Dataset, needs a free
#   login); pipe-delimited, no header row
#   MORTGAGE30US.csv from FRED (fred.stlouisfed.org/series/MORTGAGE30US), the weekly PMMS 30-year fixed rate
#
# the real files have millions of rows, so this file uses pandas column operations and groupby instead of loops over iloc;
# a loop over 3 million rows with iloc would take hours

# first 25 fields of the origination file, in file order (Freddie Mac SFLLD user guide). Later releases add fields at the
# end, so only these 25 are read and the rest are ignored
origination_columns = [
    "Credit Score", "First Payment Date", "First Time Homebuyer", "Maturity Date", "MSA", "MI Percent",
    "Number Of Units", "Occupancy Status", "Original CLTV", "Original DTI", "Original UPB", "Original LTV",
    "Original Interest Rate", "Channel", "Prepayment Penalty", "Amortization Type", "Property State",
    "Property Type", "Postal Code", "Loan ID", "Loan Purpose", "Original Loan Term", "Number Of Borrowers",
    "Seller Name", "Super Conforming"
]

# first 11 fields of the monthly performance file, in file order
performance_columns = [
    "Loan ID", "Period", "Current Actual UPB", "Delinquency Status", "Loan Age", "Remaining Months",
    "Defect Settlement Date", "Modification Flag", "Zero Balance Code", "Zero Balance Date", "Current Interest Rate"
]

# shift a YYYYMM period back by a number of months (202301 back 1 month is 202212)
def shift_period(period, months_back):
    year = period // 100
    month = period % 100
    month_index = year * 12 + (month - 1) - months_back
    return (month_index // 12) * 100 + month_index % 12 + 1

# read the FRED MORTGAGE30US csv (weekly) and average it to one rate per month
# returns a DataFrame with Period (YYYYMM integer), Market Rate (decimal) and Media Effect (1 at a 24-month low)
def load_pmms(path, lookback = 24):
    raw = pd.read_csv(path)
    # FRED has used both "DATE" and "observation_date" as the date column name
    if "observation_date" in raw.columns:
        date_column = "observation_date"
    else:
        date_column = "DATE"
    raw = raw[pd.to_numeric(raw["MORTGAGE30US"], errors = "coerce").notna()].copy()
    dates = pd.to_datetime(raw[date_column])
    raw["Period"] = dates.dt.year * 100 + dates.dt.month
    raw["Rate"] = raw["MORTGAGE30US"].astype(float) / 100

    monthly = raw.groupby("Period")["Rate"].mean().reset_index()
    monthly = monthly.rename(columns = {"Rate": "Market Rate"})

    # media effect: this month's rate is at or below every rate in the previous 24 months
    media = []
    for i in range(len(monthly)):
        if i < lookback:
            media.append(0)
        elif monthly.iloc[i]["Market Rate"] <= monthly.iloc[i - lookback:i]["Market Rate"].min():
            media.append(1)
        else:
            media.append(0)
    monthly["Media Effect"] = media

    return monthly

# read one or more origination files and keep 30-year fixed-rate loans with valid FICO and LTV
def load_originations(paths):
    tables = []
    for path in paths:
        table = pd.read_csv(path, sep = "|", header = None, usecols = range(len(origination_columns)),
                            names = origination_columns, dtype = str)
        tables.append(table)
    orig = pd.concat(tables, ignore_index = True)

    orig["Credit Score"] = pd.to_numeric(orig["Credit Score"], errors = "coerce")
    orig["Original LTV"] = pd.to_numeric(orig["Original LTV"], errors = "coerce")
    orig["Original UPB"] = pd.to_numeric(orig["Original UPB"], errors = "coerce")
    orig["Original Interest Rate"] = pd.to_numeric(orig["Original Interest Rate"], errors = "coerce") / 100
    orig["Original Loan Term"] = pd.to_numeric(orig["Original Loan Term"], errors = "coerce")
    orig["First Payment Date"] = pd.to_numeric(orig["First Payment Date"], errors = "coerce").astype("Int64")

    # 9999 and 999 are Freddie Mac's codes for "not available"
    keep = (
        (orig["Amortization Type"].str.strip() == "FRM")
        & orig["First Payment Date"].notna()
        & (orig["Original Loan Term"] == 360)
        & (orig["Credit Score"] >= 300) & (orig["Credit Score"] <= 850)
        & (orig["Original LTV"] > 0) & (orig["Original LTV"] <= 105)
    )
    orig = orig[keep].copy()

    # loan purpose: P = purchase, C = cash-out refinance, N = no-cash-out refinance
    # channel: R = retail, B = broker, C = correspondent, T = third party not specified
    orig["Refi Purpose"] = orig["Loan Purpose"].str.strip().isin(["C", "N"]).astype(int)
    orig["Third Party"] = orig["Channel"].str.strip().isin(["B", "C", "T"]).astype(int)

    return orig[["Loan ID", "First Payment Date", "Original Interest Rate", "Original UPB", "Original Loan Term",
                 "Credit Score", "Original LTV", "Refi Purpose", "Third Party"]]

# scheduled (no-prepayment) balance of a level-payment loan after k payments, closed form:
#     B_k = L * [(1 + r)^n - (1 + r)^k] / [(1 + r)^n - 1]
def scheduled_balance_after(original_balance, annual_rate, term, payments_made):
    r = annual_rate / 12
    growth_n = (1 + r)**term
    growth_k = (1 + r)**payments_made
    return original_balance * (growth_n - growth_k) / (growth_n - 1)

# build the loan-month panel from origination files, performance files and the PMMS csv
#   Prepaid = 1 in the month a loan pays off voluntarily (Zero Balance Code 01) before maturity
#   loans that leave for other reasons (codes 02, 03, 09, ...: credit events and loan sales) are 0 in their last month,
#   so they count as exposure but not as prepayments
#   max_loans keeps a random subset of loans, which helps the first runs go faster
def build_freddie_panel(origination_paths, performance_paths, pmms_path, max_loans = None, seed = 0):
    orig = load_originations(origination_paths)
    if max_loans is not None and len(orig) > max_loans:
        orig = orig.sample(n = max_loans, random_state = seed)

    tables = []
    for path in performance_paths:
        table = pd.read_csv(path, sep = "|", header = None, usecols = range(len(performance_columns)),
                            names = performance_columns, dtype = str)
        tables.append(table[table["Loan ID"].isin(orig["Loan ID"])])
    perf = pd.concat(tables, ignore_index = True)

    perf["Period"] = pd.to_numeric(perf["Period"], errors = "coerce").astype(int)
    perf["Loan Age"] = pd.to_numeric(perf["Loan Age"], errors = "coerce")
    perf["Current Actual UPB"] = pd.to_numeric(perf["Current Actual UPB"], errors = "coerce").fillna(0.0)
    perf["Zero Balance Code"] = perf["Zero Balance Code"].fillna("").str.strip()
    perf = perf.merge(orig, on = "Loan ID", how = "inner")
    perf = perf.sort_values(["Loan ID", "Period"]).reset_index(drop = True)

    # beginning balance = last month's actual UPB. Freddie Mac reports 0 UPB in the payoff month and may mask the
    # first months of a loan's life, so where last month's UPB is 0 or missing the closed-form scheduled balance is used
    previous_upb = perf.groupby("Loan ID")["Current Actual UPB"].shift(1)
    scheduled_beginning = scheduled_balance_after(perf["Original UPB"], perf["Original Interest Rate"], perf["Original Loan Term"], perf["Loan Age"] - 1)
    perf["Beginning Balance"] = np.where(previous_upb > 0, previous_upb, scheduled_beginning)

    # balance after this month's scheduled principal, using the ratio of closed-form scheduled balances
    scheduled_end = scheduled_balance_after(perf["Original UPB"], perf["Original Interest Rate"], perf["Original Loan Term"], perf["Loan Age"])
    perf["Scheduled Balance"] = perf["Beginning Balance"] * scheduled_end / scheduled_beginning

    perf["Prepaid"] = ((perf["Zero Balance Code"] == "01") & (perf["Loan Age"] < perf["Original Loan Term"] - 1)).astype(int)

    # market rate lagged one month (application to payoff), and the rate at origination (the month before first payment)
    pmms = load_pmms(pmms_path)
    perf["Rate Period"] = shift_period(perf["Period"], 1)
    perf = perf.merge(pmms.rename(columns = {"Period": "Rate Period"}), on = "Rate Period", how = "inner")
    perf["Origination Rate Period"] = shift_period(perf["First Payment Date"].astype(int), 1)
    origination_rates = pmms[["Period", "Market Rate"]].rename(columns = {"Period": "Origination Rate Period", "Market Rate": "Origination Market Rate"})
    perf = perf.merge(origination_rates, on = "Origination Rate Period", how = "inner")
    perf = perf.sort_values(["Loan ID", "Period"]).reset_index(drop = True)

    # burnout: number of EARLIER months each loan spent with more than 0.5pp of incentive
    perf["Raw Incentive"] = (perf["Original Interest Rate"] - perf["Market Rate"]) * 100
    in_money = (perf["Raw Incentive"] > 0.5).astype(int)
    perf["Months In Money"] = in_money.groupby(perf["Loan ID"]).cumsum() - in_money

    features = calculate_features(
        note_rate = perf["Original Interest Rate"],
        market_rate = perf["Market Rate"],
        loan_age = perf["Loan Age"],
        months_in_money = perf["Months In Money"],
        calendar_month = perf["Period"] % 100,
        media_effect = perf["Media Effect"],
        fico = perf["Credit Score"],
        ltv = perf["Original LTV"],
        original_balance = perf["Original UPB"],
        origination_market_rate = perf["Origination Market Rate"],
        refi_purpose = perf["Refi Purpose"],
        third_party = perf["Third Party"]
    )
    for name in feature_columns:
        perf[name] = np.asarray(features[name], dtype = float)

    # same column names as the synthetic panel
    perf = perf.rename(columns = {"Original Interest Rate": "Note Rate", "Credit Score": "FICO", "Original LTV": "LTV", "Original UPB": "Original Balance"})
    keep_columns = ["Loan ID", "Period", "Loan Age", "Note Rate", "Market Rate", "Raw Incentive", "Months In Money", "FICO", "LTV",
                    "Original Balance", "Origination Market Rate", "Beginning Balance", "Scheduled Balance", "Prepaid"] + feature_columns
    # Refi Purpose and Third Party are both raw inputs and features, so drop the duplicate names
    seen = []
    for column in keep_columns:
        if column not in seen:
            seen.append(column)
    return perf[seen]
