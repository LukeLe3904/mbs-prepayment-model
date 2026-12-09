import os
import tempfile
import numpy as np
from freddie_loader import build_freddie_panel, load_pmms, shift_period, scheduled_balance_after, origination_columns, performance_columns

float_tolerance = 1e-9
cent_tolerance = 0.01

# the real Freddie Mac files need a login, so these tests write small files in the same layout (pipe-delimited,
# no header, extra trailing fields like the real releases) and check the panel built from them by hand

# helper: one pipe-delimited line with the named fields filled in and 5 extra empty fields at the end
def make_line(columns, values):
    fields = []
    for name in columns:
        if name in values:
            fields.append(str(values[name]))
        else:
            fields.append("")
    return "|".join(fields + [""] * 5)

folder = tempfile.mkdtemp()

# loan A: 30-year fixed, 6.5%, $300k, broker purchase, first payment 202001, prepays (code 01) in 202004
# loan B: an ARM, which the loader must drop
# loan C: 30-year fixed with FICO 9999 (not available), which the loader must drop
loan_a = {"Credit Score": 750, "First Payment Date": 202001, "Original UPB": 300000, "Original LTV": 80,
          "Original Interest Rate": 6.5, "Channel": "B", "Amortization Type": "FRM", "Loan ID": "F20Q10000001",
          "Loan Purpose": "P", "Original Loan Term": 360}
loan_b = dict(loan_a)
loan_b["Loan ID"] = "F20Q10000002"
loan_b["Amortization Type"] = "ARM"
loan_c = dict(loan_a)
loan_c["Loan ID"] = "F20Q10000003"
loan_c["Credit Score"] = 9999
with open(os.path.join(folder, "sample_orig_2020.txt"), "w") as f:
    for loan in [loan_a, loan_b, loan_c]:
        f.write(make_line(origination_columns, loan) + "\n")

# loan A performance: UPB masked to 0 in its first month, normal in months 2-3, paid off in month 4
upb_month_2 = round(scheduled_balance_after(300000, 0.065, 360, 2), 2)
upb_month_3 = round(scheduled_balance_after(300000, 0.065, 360, 3), 2)
performance_rows = [
    {"Loan ID": "F20Q10000001", "Period": 202001, "Current Actual UPB": 0, "Loan Age": 1},
    {"Loan ID": "F20Q10000001", "Period": 202002, "Current Actual UPB": upb_month_2, "Loan Age": 2},
    {"Loan ID": "F20Q10000001", "Period": 202003, "Current Actual UPB": upb_month_3, "Loan Age": 3},
    {"Loan ID": "F20Q10000001", "Period": 202004, "Current Actual UPB": 0, "Loan Age": 4, "Zero Balance Code": "01"},
    {"Loan ID": "F20Q10000002", "Period": 202001, "Current Actual UPB": 0, "Loan Age": 1}
]
with open(os.path.join(folder, "sample_perf_2020.txt"), "w") as f:
    for row in performance_rows:
        f.write(make_line(performance_columns, row) + "\n")

# PMMS: weekly rates for Nov 2019 to Apr 2020 in the FRED csv layout; Dec 2019 averages 6.1%, Jan 5.5%, Feb 5.0%, Mar 4.5%
with open(os.path.join(folder, "MORTGAGE30US.csv"), "w") as f:
    f.write("observation_date,MORTGAGE30US\n")
    f.write("2019-11-07,6.2\n2019-12-05,6.0\n2019-12-19,6.2\n2020-01-09,5.5\n2020-02-06,5.0\n2020-03-05,4.4\n2020-03-19,4.6\n2020-04-02,4.3\n")

panel = build_freddie_panel([os.path.join(folder, "sample_orig_2020.txt")], [os.path.join(folder, "sample_perf_2020.txt")],
                            os.path.join(folder, "MORTGAGE30US.csv"))

# filter test: only loan A survives (the ARM and the missing-FICO loan are dropped), with all 4 of its months
assert list(panel["Loan ID"].unique()) == ["F20Q10000001"]
assert len(panel) == 4

# period test: shifting back one month crosses the year boundary correctly
assert shift_period(202001, 1) == 201912
assert shift_period(202003, 14) == 201901

# PMMS test: weekly rates are averaged to months
pmms = load_pmms(os.path.join(folder, "MORTGAGE30US.csv"))
assert abs(pmms[pmms["Period"] == 201912].iloc[0]["Market Rate"] - 0.061) < float_tolerance

# rate lag test: each month uses the previous month's PMMS, and the origination rate is the month before first payment
expected_market = [0.061, 0.055, 0.05, 0.045]
for i in range(len(panel)):
    assert abs(panel.iloc[i]["Market Rate"] - expected_market[i]) < float_tolerance
    assert abs(panel.iloc[i]["Origination Market Rate"] - 0.061) < float_tolerance
assert abs(panel.iloc[0]["SATO"] - 0.4) < float_tolerance

# prepayment flag test: only the zero-balance month with code 01 is a prepayment
assert list(panel["Prepaid"]) == [0, 0, 0, 1]

# balance test: month 1 (no prior UPB) uses the original balance, month 2 the closed-form fill-in for the masked month,
# months 3 and 4 the reported UPB of the month before
assert abs(panel.iloc[0]["Beginning Balance"] - 300000) < cent_tolerance
assert abs(panel.iloc[1]["Beginning Balance"] - scheduled_balance_after(300000, 0.065, 360, 1)) < cent_tolerance
assert abs(panel.iloc[2]["Beginning Balance"] - upb_month_2) < cent_tolerance
assert abs(panel.iloc[3]["Beginning Balance"] - upb_month_3) < cent_tolerance
assert abs(panel.iloc[3]["Scheduled Balance"] - upb_month_3 * scheduled_balance_after(300000, 0.065, 360, 4) / scheduled_balance_after(300000, 0.065, 360, 3)) < cent_tolerance

# burnout test: incentives are 0.4, 1.0, 1.5, 2.0pp; only months strictly above 0.5pp count, and only for later months
assert list(panel["Months In Money"]) == [0, 0, 1, 2]

# feature test: broker purchase loan, Third Party 1 and Refi Purpose 0; April is not summer
assert (panel["Third Party"] == 1.0).all() and (panel["Refi Purpose"] == 0.0).all()
assert (panel["Summer"] == 0.0).all()

print("All 9 tests passed")
