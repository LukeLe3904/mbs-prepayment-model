import numpy as np
import pandas as pd
from scipy.stats import chi2
from prepay_conventions import smm_to_cpr, psa_cpr
from prepay_model import (feature_columns, true_coefficients, calculate_features, calculate_smm, is_multi_year_low,
                          create_rate_path, create_synthetic_loan_tape, simulate_prepayments, fit_prepayment_model,
                          calculate_pool_cpr, project_pool_cpr)
from backtest import calculate_psa_smm, fit_psa_speed, fit_constant_smm, calculate_auc

float_tolerance = 1e-9
cent_tolerance = 0.01

# known-answer test on the features: a 6.5% loan, 5.0% market rate, 12 months old, 6 months in the money, in July,
# at a multi-year low, FICO 760, LTV 70, $350k, originated when the market was 6.0%, a broker refinance
features = calculate_features(0.065, 0.05, 12, 6, 7, 1, 760, 70, 350_000, 0.06, 1, 1)
expected = {"Incentive": 1.5, "Lock In": 0.0, "Seasoning Ramp": 0.5, "Burnout": 0.5, "Summer": 1.0, "Media Effect": 1.0,
            "FICO Score": 0.6, "LTV Score": -1.0, "Loan Size": 3.5, "SATO": 0.5, "Refi Purpose": 1.0, "Third Party": 1.0}
for name in feature_columns:
    assert abs(features[name] - expected[name]) < float_tolerance
# the incentive caps: +4pp is capped at 2.5 with no lock-in, -3pp is a 2pp lock-in with no incentive
high = calculate_features(0.09, 0.05, 40, 0, 1, 0, 700, 80, 100_000, 0.09, 0, 0)
low = calculate_features(0.03, 0.06, 40, 0, 1, 0, 700, 80, 100_000, 0.03, 0, 0)
assert abs(high["Incentive"] - 2.5) < float_tolerance and high["Lock In"] == 0.0
assert abs(low["Lock In"] + 2.0) < float_tolerance and low["Incentive"] == 0.0
assert high["Seasoning Ramp"] == 1.0

# known-answer test on the hazard: with every feature at 0 the SMM is the logistic of the intercept, and it rises with incentive
zero_features = {}
for name in feature_columns:
    zero_features[name] = 0.0
assert abs(calculate_smm(true_coefficients, zero_features) - 1 / (1 + np.exp(6.3))) < float_tolerance
previous_smm = 0.0
for incentive in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
    zero_features["Incentive"] = incentive
    smm = calculate_smm(true_coefficients, zero_features)
    assert smm > previous_smm
    previous_smm = smm

# media effect test: a falling path hits a new low, a rising one does not, and there is no flag without 24 months of history
falling = np.linspace(0.07, 0.05, 30)
rising = np.linspace(0.05, 0.07, 30)
assert is_multi_year_low(falling, 29) == 1
assert is_multi_year_low(rising, 29) == 0
assert is_multi_year_low(falling, 10) == 0

# simulation consistency test: within each loan the balance rolls forward, at most one prepayment happens and it is the
# loan's last row, the recorded SMM equals the hazard recomputed from the recorded features, and the same seed reproduces the panel
rate_path = create_rate_path(144, seed = 0)
loan_tape = create_synthetic_loan_tape(4000, rate_path, last_origination_period = 120, seed = 0)
panel = simulate_prepayments(loan_tape, rate_path, seed = 1)
small_panel = panel[panel["Loan ID"] <= 50]
for loan_id in small_panel["Loan ID"].unique():
    loan_rows = small_panel[small_panel["Loan ID"] == loan_id]
    for i in range(1, len(loan_rows)):
        assert abs(loan_rows.iloc[i]["Beginning Balance"] - loan_rows.iloc[i - 1]["Scheduled Balance"]) < cent_tolerance
    assert loan_rows["Prepaid"].sum() <= 1
    if loan_rows["Prepaid"].sum() == 1:
        assert loan_rows.iloc[-1]["Prepaid"] == 1
for i in range(len(small_panel)):
    row = small_panel.iloc[i]
    assert abs(calculate_smm(true_coefficients, row) - row["True SMM"]) < float_tolerance
assert simulate_prepayments(loan_tape.iloc[:50], rate_path, seed = 1).equals(simulate_prepayments(loan_tape.iloc[:50], rate_path, seed = 1))

# frequency test: the share of loan-months that prepaid must match the average true SMM within sampling error
# (the prepayment draws are independent Bernoulli trials, so the standard error is sqrt(sum p(1-p)) / n)
n_rows = len(panel)
standard_error = np.sqrt((panel["True SMM"] * (1 - panel["True SMM"])).sum()) / n_rows
assert abs(panel["Prepaid"].mean() - panel["True SMM"].mean()) < 4 * standard_error

# parameter-recovery test: fitting the model to a tape generated from known coefficients must give them back.
# A joint Wald test is used instead of 13 separate checks: (b - beta)' Cov^-1 (b - beta) ~ chi-square with 13 degrees of
# freedom if the fit is unbiased and its standard errors are right. No single coefficient may be more than 4 SE off
fitted_model = fit_prepayment_model(panel)
names = list(true_coefficients.keys())
difference = fitted_model.params[names].to_numpy() - np.array([true_coefficients[name] for name in names])
covariance = fitted_model.cov_params().loc[names, names].to_numpy()
wald_statistic = difference @ np.linalg.solve(covariance, difference)
assert chi2.sf(wald_statistic, df = len(names)) > 0.001
for name in names:
    assert abs(fitted_model.params[name] - true_coefficients[name]) < 4 * fitted_model.bse[name]

# pool CPR test: a constant SMM on every row rolls up to exactly the matching CPR in every period
constant_panel = panel[["Period", "Scheduled Balance"]].copy()
constant_panel["Flat SMM"] = 0.01
pool_cpr = calculate_pool_cpr(constant_panel, "Flat SMM")
assert (np.abs(pool_cpr - smm_to_cpr(0.01)) < float_tolerance).all()

# projection test: for a single loan the first projected month equals the hazard computed directly, and a pool
# projected under lower rates prepays faster in every one of the first 12 months than under higher rates
last_period = int(panel["Period"].max())
active = panel[(panel["Period"] == last_period) & (panel["Prepaid"] == 0)].reset_index(drop = True)
one_loan = active.iloc[[0]].reset_index(drop = True)
loan = one_loan.iloc[0]
flat_rates = np.full(12, rate_path[-1])
projected = project_pool_cpr(true_coefficients, one_loan, flat_rates, rate_path)
direct = calculate_features(loan["Note Rate"], flat_rates[0], loan["Loan Age"], loan["Months In Money"], 1,
                            is_multi_year_low(np.concatenate([rate_path, flat_rates]), len(rate_path)),
                            loan["FICO"], loan["LTV"], loan["Original Balance"], loan["Origination Market Rate"],
                            loan["Refi Purpose"], loan["Third Party"])
assert abs(projected[0] - smm_to_cpr(calculate_smm(true_coefficients, direct))) < float_tolerance
sample_pool = active.iloc[:200].reset_index(drop = True)
down = project_pool_cpr(true_coefficients, sample_pool, flat_rates - 0.01, rate_path)
up = project_pool_cpr(true_coefficients, sample_pool, flat_rates + 0.01, rate_path)
assert (down > up).all()

# PSA tests: the column version matches psa_cpr row by row, and fitting a PSA speed to a panel whose "prepayments"
# are exactly the 250 PSA expected values gives back 250
psa_check = panel.iloc[:500]
psa_smm = calculate_psa_smm(psa_check, 250)
for i in range(len(psa_check)):
    assert abs(smm_to_cpr(psa_smm[i]) - psa_cpr(int(psa_check.iloc[i]["Loan Age"]), 250)) < float_tolerance
psa_panel = panel[["Period", "Loan Age", "Scheduled Balance"]].copy()
psa_panel["Prepaid"] = calculate_psa_smm(psa_panel, 250)
assert fit_psa_speed(psa_panel) == 250

# benchmark tests: the constant SMM is the balance-weighted prepay rate, a constant score has AUC 0.5,
# a perfect score has AUC 1, and a hand-computed case gives 0.75
assert abs(fit_constant_smm(panel) - (panel["Prepaid"] * panel["Scheduled Balance"]).sum() / panel["Scheduled Balance"].sum()) < float_tolerance
outcome = np.array([0, 0, 1, 1])
assert calculate_auc(outcome, np.full(4, 0.3)) == 0.5
assert calculate_auc(outcome, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
# pairs (prepaid, not prepaid): (0.35 vs 0.1, 0.4) and (0.8 vs 0.1, 0.4) -> 3 of 4 ranked correctly
assert calculate_auc(outcome, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75

print("All 12 tests passed")
