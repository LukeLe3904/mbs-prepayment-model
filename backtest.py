import numpy as np
import pandas as pd
from scipy.stats import rankdata
from prepay_model import fit_prepayment_model, predict_smm, calculate_pool_cpr

# out-of-sample backtest: fit every model on the training months, predict the test months, and compare each model's
# predicted pool CPR with the realized CPR. The fitted model has to beat two market-convention benchmarks:
#   Constant CPR: the training period's average speed, applied to every loan in every month (the "do nothing" model)
#   Fitted PSA:   the PSA speed that best fits the training months; it knows loan age and nothing else

# split the panel by calendar period: rows up to and including last_training_period are the training set
def split_panel(panel, last_training_period):
    train = panel[panel["Period"] <= last_training_period].copy()
    test = panel[panel["Period"] > last_training_period].copy()
    return train, test

# constant CPR benchmark: the balance-weighted average SMM over the whole training set, as one number
def fit_constant_smm(train):
    return (train["Prepaid"] * train["Scheduled Balance"]).sum() / train["Scheduled Balance"].sum()

# SMM implied by a PSA speed for every row of a panel, from each row's loan age (same curve as psa_cpr in
# prepay_conventions, written on whole columns so it can be run on millions of rows)
def calculate_psa_smm(panel, psa_speed):
    base_cpr = 0.06 * np.minimum(panel["Loan Age"].to_numpy(), 30) / 30
    cpr = np.minimum(base_cpr * psa_speed / 100, 1.0)
    return 1 - (1 - cpr)**(1 / 12)

# fitted PSA benchmark: try every speed on the grid and keep the one with the smallest sum of squared errors
# between the predicted and realized monthly pool CPR over the training months
def fit_psa_speed(train, speed_grid = None):
    if speed_grid is None:
        speed_grid = np.arange(25, 1005, 5)

    actual_cpr = calculate_pool_cpr(train, "Prepaid")
    work = train[["Period", "Loan Age", "Scheduled Balance"]].copy()

    best_speed = speed_grid[0]
    best_error = np.inf
    for k in range(len(speed_grid)):
        work["PSA SMM"] = calculate_psa_smm(work, speed_grid[k])
        psa_cpr_by_period = calculate_pool_cpr(work, "PSA SMM")
        squared_error = ((psa_cpr_by_period - actual_cpr)**2).sum()
        if squared_error < best_error:
            best_error = squared_error
            best_speed = speed_grid[k]

    return best_speed

# area under the ROC curve: the probability that a randomly chosen loan-month that prepaid was given a higher predicted
# SMM than a randomly chosen one that did not (0.5 = no better than a coin flip, 1.0 = perfect ranking).
# Computed with the Mann-Whitney rank formula; tied scores share the average rank, which is why a constant model scores 0.5
def calculate_auc(prepaid, score):
    prepaid = np.asarray(prepaid)
    ranks = rankdata(score)
    n_prepaid = prepaid.sum()
    n_not_prepaid = len(prepaid) - n_prepaid
    rank_sum = ranks[prepaid == 1].sum()
    return (rank_sum - n_prepaid * (n_prepaid + 1) / 2) / (n_prepaid * n_not_prepaid)

# run the full backtest and return three things:
#   monthly:  realized and predicted pool CPR for every test month
#   metrics:  one row per model with RMSE and mean error of monthly CPR, the error in total prepaid balance, and AUC
#   test:     the test panel with every model's predicted SMM added (used for the S-curve table)
def run_backtest(panel, last_training_period):
    train, test = split_panel(panel, last_training_period)

    # fit the three models on the training months only
    fitted_model = fit_prepayment_model(train)
    constant_smm = fit_constant_smm(train)
    psa_speed = fit_psa_speed(train)

    # predict the test months
    test["Model SMM"] = predict_smm(fitted_model, test)
    test["Constant SMM"] = constant_smm
    test["PSA SMM"] = calculate_psa_smm(test, psa_speed)

    monthly = pd.DataFrame({"Actual CPR": calculate_pool_cpr(test, "Prepaid")})
    model_names = {"Model": "Model SMM", "Constant": "Constant SMM", f"PSA {psa_speed:.0f}": "PSA SMM"}
    for name in model_names:
        monthly[name + " CPR"] = calculate_pool_cpr(test, model_names[name])

    actual_prepaid_balance = (test["Prepaid"] * test["Scheduled Balance"]).sum()
    metrics = []
    for name in model_names:
        smm_column = model_names[name]
        error = monthly[name + " CPR"] - monthly["Actual CPR"]
        predicted_prepaid_balance = (test[smm_column] * test["Scheduled Balance"]).sum()
        metrics.append({
            "Model": name,
            "RMSE CPR": np.sqrt((error**2).mean()),
            "Mean Error CPR": error.mean(),
            "Prepaid Balance Error": predicted_prepaid_balance / actual_prepaid_balance - 1,
            "AUC": calculate_auc(test["Prepaid"], test[smm_column])
        })

    return monthly, pd.DataFrame(metrics), test, fitted_model
