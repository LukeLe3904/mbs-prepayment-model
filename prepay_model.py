import numpy as np
import pandas as pd
import statsmodels.api as sm

# loan-level prepayment hazard model
# each loan-month is one observation: did the loan pay off in full this month (1) or not (0)?
# the monthly payoff probability is the SMM, modelled as a logistic function of the loan's characteristics:
#     SMM = 1 / (1 + exp(-(b0 + b1 * x1 + ... + bk * xk)))
# the same feature definitions are used for the synthetic tape, the Freddie Mac data and the forward projection,
# so the model sees identical inputs everywhere

# the features follow the two prepayment components in the Agency MBS Overview deck (slides 16-33):
#   turnover (home sales, moves): Seasoning Ramp, Summer, Lock In
#   refinancing: Incentive (the S-curve), Burnout, Media Effect, Loan Size, FICO Score, LTV Score, SATO, Refi Purpose, Third Party
feature_columns = ["Incentive", "Lock In", "Seasoning Ramp", "Burnout", "Summer", "Media Effect",
                   "FICO Score", "LTV Score", "Loan Size", "SATO", "Refi Purpose", "Third Party"]

# coefficients used to generate the synthetic tape. Fitting the model to that tape must give these numbers back
# (within sampling error), which tests the whole fitting chain against a known answer
true_coefficients = {
    "const": -6.3,              # with a fully seasoned ramp this gives about 0.6% SMM (7% CPR) at the money, inside the deck's 6-10% CPR turnover range
    "Incentive": 1.1,           # per percentage point of positive rate incentive: the refinancing S-curve
    "Lock In": 0.3,             # per percentage point of negative incentive (the feature is negative, so out-of-the-money loans slow down);
                                # much flatter than the refi slope because only turnover is left (deck slide 22)
    "Seasoning Ramp": 1.2,      # new loans rarely prepay; speeds go "up the ramp" over about 24 months (deck slide 27)
    "Burnout": -0.25,           # per year spent in the money: borrowers who could have refinanced and didn't are slower
    "Summer": 0.2,              # home sales peak May to August (school calendar, weather)
    "Media Effect": 0.3,        # borrowers refinance more aggressively when rates hit multi-year lows (deck slide 28)
    "FICO Score": 0.3,          # per 100 FICO points: stronger borrowers find it easier to qualify for a new loan
    "LTV Score": -0.1,          # per 10 LTV points: high-LTV borrowers have less equity to refinance with
    "Loan Size": 0.05,          # per $100k: refinancing costs are partly fixed, so bigger loans recoup them faster
    "SATO": -0.4,               # per percentage point of spread at origination: borrowers who paid above market are credit constrained
    "Refi Purpose": -0.1,       # loans that were themselves refinances (vs purchases)
    "Third Party": 0.15         # broker / correspondent channel: originators paid from closing costs solicit refinances (deck slide 33)
}

# calculate the model features from raw loan data. Written with numpy functions so it works the same on one loan (numbers)
# or on a whole DataFrame column at once (the Freddie Mac loader)
#   note_rate, market_rate and origination_market_rate are decimals (0.065); incentive and SATO are in percentage points
#   months_in_money is how many earlier months the loan spent with more than 0.5pp of incentive
#   media_effect is 1 when the market rate is at a multi-year low (see is_multi_year_low)
#   refi_purpose and third_party are 1/0 flags
def calculate_features(note_rate, market_rate, loan_age, months_in_money, calendar_month, media_effect, fico, ltv,
                       original_balance, origination_market_rate, refi_purpose, third_party):
    raw_incentive = (note_rate - market_rate) * 100
    # the positive and negative sides of the incentive get separate slopes: refinancing responds strongly to positive
    # incentive, while a negative incentive only slows turnover (lock-in). Both are capped: past about 2.5pp everyone
    # who can refinance already wants to, and below -2pp the lock-in is already complete. The caps flatten the two
    # ends of the S-curve
    incentive = np.clip(raw_incentive, 0.0, 2.5)
    lock_in = np.clip(raw_incentive, -2.0, 0.0)

    return {
        "Incentive": incentive,
        "Lock In": lock_in,
        "Seasoning Ramp": np.minimum(loan_age, 24) / 24,
        "Burnout": months_in_money / 12,
        "Summer": np.where((calendar_month >= 5) & (calendar_month <= 8), 1.0, 0.0),
        "Media Effect": media_effect * 1.0,
        "FICO Score": (fico - 700) / 100,
        "LTV Score": (ltv - 80) / 10,
        "Loan Size": original_balance / 100_000,
        "SATO": (note_rate - origination_market_rate) * 100,
        "Refi Purpose": refi_purpose * 1.0,
        "Third Party": third_party * 1.0
    }

# media effect flag: 1 if the rate at position index is at or below every rate in the previous lookback months
# (a multi-year low), 0 otherwise. Needs at least lookback months of history before index
def is_multi_year_low(rate_history, index, lookback = 24):
    if index < lookback:
        return 0
    previous_low = rate_history[index - lookback]
    for k in range(index - lookback, index):
        if rate_history[k] < previous_low:
            previous_low = rate_history[k]
    if rate_history[index] <= previous_low:
        return 1
    else:
        return 0

# monthly prepayment probability (SMM) from a set of coefficients and one loan's features
# works with the true coefficients (simulation) or with the fitted coefficients (projection)
def calculate_smm(coefficients, features):
    linear_score = coefficients["const"]
    for name in feature_columns:
        linear_score += coefficients[name] * features[name]
    return 1 / (1 + np.exp(-linear_score))

# simulate a monthly 30-year mortgage rate path as a mean-reverting random walk with a floor:
#     rate_t = rate_(t-1) + mean_reversion * (long_run_rate - rate_(t-1)) + monthly_volatility * shock_t
# period 1 is January of year 1, so the calendar month of period t is (t - 1) % 12 + 1
def create_rate_path(n_months, start_rate = 0.065, long_run_rate = 0.06, mean_reversion = 0.02, monthly_volatility = 0.0022, floor = 0.025, seed = 0):
    rng = np.random.default_rng(seed)
    rates = [start_rate]
    for month in range(2, n_months + 1):
        previous_rate = rates[-1]
        new_rate = previous_rate + mean_reversion * (long_run_rate - previous_rate) + monthly_volatility * rng.standard_normal()
        if new_rate < floor:
            new_rate = floor
        rates.append(new_rate)
    return np.array(rates)

# create a tape of 30-year fixed-rate loans originated at random periods along the rate path
# each loan's note rate is the market rate in its origination month plus a borrower-specific spread
def create_synthetic_loan_tape(n_loans, rate_path, last_origination_period, seed = 0):
    rng = np.random.default_rng(seed)

    loans = []

    for i in range(1, n_loans + 1):
        loan_id = i
        origination_period = int(rng.integers(1, last_origination_period + 1))
        # note rates are quoted in eighths of a percent
        note_rate = round((rate_path[origination_period - 1] + rng.normal(0, 0.0025)) * 800) / 800
        original_balance = round(rng.uniform(100_000, 766_550), -3)
        fico = int(rng.integers(620, 821))
        ltv = int(rng.integers(55, 98))
        # about 40% of loans are refinances and 35% come through a broker or correspondent
        refi_purpose = int(rng.random() < 0.40)
        third_party = int(rng.random() < 0.35)
        loans.append({
            "Loan ID": loan_id,
            "Origination Period": origination_period,
            "Note Rate": note_rate,
            "Origination Market Rate": rate_path[origination_period - 1],
            "Original Balance": original_balance,
            "Original Term": 360,
            "FICO": fico,
            "LTV": ltv,
            "Refi Purpose": refi_purpose,
            "Third Party": third_party
        })

    return pd.DataFrame(loans)

# run every loan forward month by month from its first payment until it prepays or the rate path ends, and record
# one row per loan-month (the panel). In each month the loan pays its scheduled principal, then prepays in full
# with probability SMM from the true coefficients
# the market rate is lagged one month because a refinance takes about a month from application to payoff
def simulate_prepayments(loan_tape, rate_path, coefficients = true_coefficients, seed = 1):
    rng = np.random.default_rng(seed)
    n_periods = len(rate_path)

    panel = []

    for i in range(len(loan_tape)):
        loan = loan_tape.iloc[i]
        monthly_rate = loan["Note Rate"] / 12
        term = int(loan["Original Term"])
        balance = loan["Original Balance"]
        months_in_money = 0

        for period in range(int(loan["Origination Period"]) + 1, n_periods + 1):
            loan_age = period - int(loan["Origination Period"])
            if loan_age > term:
                break

            # scheduled principal on the level payment over the remaining term
            months_left = term - loan_age + 1
            scheduled_payment = balance * monthly_rate / (1 - (1 + monthly_rate)**(-months_left))
            scheduled_principal = scheduled_payment - balance * monthly_rate
            scheduled_balance = balance - scheduled_principal

            market_rate = rate_path[period - 2]
            calendar_month = (period - 1) % 12 + 1
            media_effect = is_multi_year_low(rate_path, period - 2)
            features = calculate_features(loan["Note Rate"], market_rate, loan_age, months_in_money, calendar_month, media_effect,
                                          loan["FICO"], loan["LTV"], loan["Original Balance"], loan["Origination Market Rate"],
                                          loan["Refi Purpose"], loan["Third Party"])
            smm = calculate_smm(coefficients, features)

            if rng.random() < smm:
                prepaid = 1
            else:
                prepaid = 0

            row = {
                "Loan ID": int(loan["Loan ID"]),
                "Period": period,
                "Loan Age": loan_age,
                "Note Rate": loan["Note Rate"],
                "Market Rate": market_rate,
                "Raw Incentive": (loan["Note Rate"] - market_rate) * 100,
                "Months In Money": months_in_money,
                "FICO": loan["FICO"],
                "LTV": loan["LTV"],
                "Original Balance": loan["Original Balance"],
                "Origination Market Rate": loan["Origination Market Rate"],
                "Beginning Balance": balance,
                "Scheduled Balance": scheduled_balance,
                "True SMM": smm,
                "Prepaid": prepaid
            }
            for name in feature_columns:
                row[name] = float(features[name])
            panel.append(row)

            if prepaid == 1:
                break

            # this month's incentive counts toward burnout from next month on
            if (loan["Note Rate"] - market_rate) * 100 > 0.5:
                months_in_money += 1
            balance = scheduled_balance

    return pd.DataFrame(panel)

# fit the logistic hazard model by maximum likelihood (statsmodels Logit) on the loan-month panel
# returns the fitted statsmodels result: .params are the coefficients and .bse their standard errors
def fit_prepayment_model(panel, features = feature_columns):
    x = sm.add_constant(panel[features], has_constant = "add")
    model = sm.Logit(panel["Prepaid"], x)
    return model.fit(disp = 0)

# predicted SMM for every row of a panel from a fitted model
def predict_smm(fitted_model, panel, features = feature_columns):
    x = sm.add_constant(panel[features], has_constant = "add")
    return fitted_model.predict(x).to_numpy()

# roll loan-level SMMs up to a pool CPR for every period, weighting each loan by its balance after scheduled principal
# (the balance that is exposed to prepayment). With smm_column = "Prepaid" this gives the realized pool CPR
# groupby is used instead of a loop because the Freddie Mac panel has millions of rows
def calculate_pool_cpr(panel, smm_column):
    weighted = panel[smm_column] * panel["Scheduled Balance"]
    prepaid_balance = weighted.groupby(panel["Period"]).sum()
    exposed_balance = panel["Scheduled Balance"].groupby(panel["Period"]).sum()
    pool_smm = prepaid_balance / exposed_balance
    return 1 - (1 - pool_smm)**12

# S-curve table: realized and predicted CPR by bucket of rate incentive, the standard picture of a prepayment model
# smm_columns is a list of panel columns holding predicted SMMs (for example "Model SMM")
def create_s_curve_table(panel, smm_columns, bucket_edges = None):
    if bucket_edges is None:
        bucket_edges = [-3.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

    rows = []
    for j in range(len(bucket_edges) - 1):
        low = bucket_edges[j]
        high = bucket_edges[j + 1]
        in_bucket = panel[(panel["Raw Incentive"] >= low) & (panel["Raw Incentive"] < high)]
        if len(in_bucket) == 0:
            continue

        exposed_balance = in_bucket["Scheduled Balance"].sum()
        row = {
            "Incentive Bucket": f"{low:+.2f} to {high:+.2f}",
            "Loan Months": len(in_bucket),
            "Actual CPR": 1 - (1 - (in_bucket["Prepaid"] * in_bucket["Scheduled Balance"]).sum() / exposed_balance)**12
        }
        for column in smm_columns:
            column_smm = (in_bucket[column] * in_bucket["Scheduled Balance"]).sum() / exposed_balance
            row[column.replace("SMM", "CPR")] = 1 - (1 - column_smm)**12
        rows.append(row)

    return pd.DataFrame(rows)

# project the expected pool CPR forward under a market-rate scenario (one rate per future month)
# each surviving loan carries a weight = probability it has not prepaid yet x its scheduled balance; every month
# the pool SMM is the weighted average of the loans' SMMs, and each loan's survival probability shrinks by (1 - SMM)
# loan_state needs one row per loan with: Note Rate, Loan Age, Months In Money, FICO, LTV, Original Balance,
# Origination Market Rate, Refi Purpose, Third Party and Beginning Balance (the panel has all of these columns)
# rate_history is the market rate path up to the last observed month, so the media effect can look back over it
def project_pool_cpr(coefficients, loan_state, rate_scenario, rate_history, start_calendar_month = 1, term = 360):
    n_months = len(rate_scenario)
    # one combined rate series (history, then the scenario) for the multi-year-low check
    full_rates = np.concatenate([np.asarray(rate_history), np.asarray(rate_scenario)])
    n_history = len(rate_history)
    n_loans = len(loan_state)

    # loan characteristics pulled out of the DataFrame once, as plain lists: this function runs months x loans x scenarios
    # times, and reading a row with iloc inside that loop is about 50 times slower
    note_rate = loan_state["Note Rate"].tolist()
    fico = loan_state["FICO"].tolist()
    ltv = loan_state["LTV"].tolist()
    original_balance = loan_state["Original Balance"].tolist()
    origination_market_rate = loan_state["Origination Market Rate"].tolist()
    refi_purpose = loan_state["Refi Purpose"].tolist()
    third_party = loan_state["Third Party"].tolist()

    # running state for each loan, copied so the inputs are not changed
    survival = [1.0] * n_loans
    balance = loan_state["Beginning Balance"].astype(float).tolist()
    loan_age = loan_state["Loan Age"].astype(int).tolist()
    months_in_money = loan_state["Months In Money"].astype(float).tolist()

    pool_cpr = []

    for month in range(n_months):
        calendar_month = (start_calendar_month - 1 + month) % 12 + 1
        media_effect = is_multi_year_low(full_rates, n_history + month)
        weighted_smm = 0.0
        total_weight = 0.0

        for i in range(n_loans):
            if loan_age[i] > term or balance[i] <= 0:
                continue

            months_left = term - loan_age[i] + 1
            monthly_rate = note_rate[i] / 12
            scheduled_payment = balance[i] * monthly_rate / (1 - (1 + monthly_rate)**(-months_left))
            scheduled_balance = balance[i] - (scheduled_payment - balance[i] * monthly_rate)

            features = calculate_features(note_rate[i], rate_scenario[month], loan_age[i], months_in_money[i], calendar_month, media_effect,
                                          fico[i], ltv[i], original_balance[i], origination_market_rate[i],
                                          refi_purpose[i], third_party[i])
            smm = calculate_smm(coefficients, features)

            weight = survival[i] * scheduled_balance
            weighted_smm += weight * smm
            total_weight += weight

            # roll the loan forward one month
            survival[i] = survival[i] * (1 - smm)
            if (note_rate[i] - rate_scenario[month]) * 100 > 0.5:
                months_in_money[i] += 1
            balance[i] = scheduled_balance
            loan_age[i] += 1

        if total_weight > 0:
            pool_cpr.append(1 - (1 - weighted_smm / total_weight)**12)
        else:
            pool_cpr.append(0.0)

    return np.array(pool_cpr)
