# Agency MBS Prepayment Model

**High-level summary:** A loan-level prepayment model for agency mortgage pass-throughs, built in Python with an emphasis on model validation. A monthly logistic hazard model predicts each loan's probability of paying off (SMM) from the drivers in the Agency MBS Overview deck: refinancing incentive (the S-curve), lock-in, seasoning, burnout, seasonality, media effect, loan size, FICO, LTV, SATO, loan purpose and origination channel. The fitted model is backtested out of sample against two market-convention benchmarks (constant CPR and a best-fit PSA speed), then used to project the pool under parallel rate shifts to measure WAL extension/contraction and negative convexity. The same code runs on a synthetic tape with known true coefficients, or on Freddie Mac's public Single-Family Loan-Level Dataset.

## Status

**Work in progress.** Current results come from a synthetic loan tape with known true coefficients, which validates the fitting and backtest pipeline but not the model's real-world accuracy.

- Done: cash-flow conventions, logistic prepayment model, benchmarks and backtest, rate-shift risk analysis, Freddie Mac loader (tested on hand-built files in the Freddie Mac layout), 30 passing tests.
- Next: out-of-sample backtest on Freddie Mac 2018–2023 data (fit through 2021, test on the 2022–23 rate rise), then home-price and unemployment effects.

The Freddie Mac and FRED data files are not included in this repository; see *How to run* for where to download them.

## Project structure

| File | Purpose |
|---|---|
| `prepay_conventions.py` | SMM/CPR conversion, PSA curve, pass-through cash flows under any CPR vector, WAL, price |
| `prepay_model.py` | Feature definitions, true coefficients, rate path, synthetic loan tape, loan-month simulation, logistic fit, pool CPR roll-up, S-curve table, forward projection |
| `backtest.py` | Train/test split by calendar period, constant-CPR and fitted-PSA benchmarks, AUC, backtest metrics |
| `freddie_loader.py` | Reads Freddie Mac `sample_orig_YYYY.txt` / `sample_perf_YYYY.txt` and FRED `MORTGAGE30US.csv` into the same panel format |
| `test_prepay_conventions.py` | 9 tests: known answers, numpy-financial benchmark, conservation, WAL and price monotonicity, invalid inputs |
| `test_prepay_model.py` | 12 tests: features, hazard, simulation consistency, frequency check, parameter recovery (joint Wald test), projection, PSA fit, AUC |
| `test_freddie_loader.py` | 9 tests on hand-built files in the Freddie Mac layout: filters, rate lag, balance fill-in, prepay flag, burnout |
| `main.py` | Demo: PSA cash flow table, coefficient recovery, backtest, S-curve, rate-shift risk table, charts |

## Methodology

### Conventions (deck slides 8, 15)

SMM = 1 − (1 − CPR)^(1/12). 100% PSA ramps CPR from 0.2% in month 1 by 0.2% a month to 6% at month 30, flat after. The pass-through engine re-amortizes the pool each month over the remaining term at the WAC, pays scheduled principal, then prepays SMM × (balance after scheduled principal); the investor receives the net coupon (WAC minus servicing and guarantee fee).

### Prepayment model (deck slides 16–33)

Each loan-month is one Bernoulli trial (paid off in full or not). The monthly probability is

    SMM = 1 / (1 + exp(−(b0 + Σ b_k · x_k)))

| Feature | Definition | Component |
|---|---|---|
| Incentive | note rate − market rate, floored at 0, capped at 2.5pp | Refinance (S-curve) |
| Lock In | note rate − market rate, capped at 0, floored at −2pp | Turnover |
| Seasoning Ramp | min(loan age, 24) / 24 | Turnover |
| Burnout | earlier months with > 0.5pp incentive, in years | Refinance |
| Summer | 1 in May–August | Turnover |
| Media Effect | 1 when the market rate is at a 24-month low | Refinance |
| FICO Score, LTV Score, Loan Size | (FICO − 700)/100, (LTV − 80)/10, balance/$100k | Refinance |
| SATO | note rate − market rate at origination | Refinance |
| Refi Purpose, Third Party | loan was a refinance; broker or correspondent channel | Refinance |

The market rate is lagged one month (application to payoff). Separate slopes on positive and negative incentive, with caps, give the S-curve its flat ends. The model is fitted by maximum likelihood (statsmodels Logit). Loan SMMs are rolled up to a pool CPR weighted by the balance exposed to prepayment.

### Benchmarks

- **Constant CPR:** the training period's balance-weighted average speed for every loan and month.
- **Fitted PSA:** the PSA speed (grid 25–1000) minimizing squared error in monthly pool CPR over the training period.
- Metrics on the test period: RMSE and mean error of monthly pool CPR, error in total prepaid balance, and AUC (how well each model ranks which loans prepay).

### Prepayment risk

The surviving pool is projected month by month under flat rate scenarios (−200 to +200bp): each loan carries a survival-weighted balance, and the pool CPR is the weighted average SMM. The CPR vector feeds the pass-through engine. Effective duration and convexity come from the ±100bp prices and are compared with the same base-case cash flows held fixed.

## Validation approach

- **Known answers:** 6% CPR = 0.5143% SMM; PSA ramp points; hand-computed features; logistic intercept.
- **Independent benchmark:** at 0 CPR every month's scheduled principal matches `numpy_financial.ppmt`.
- **Conservation:** total principal returned equals the starting balance at any speed; balances roll forward.
- **Parameter recovery:** the synthetic tape is generated from known coefficients; fitting must recover them jointly (Wald χ² with 13 degrees of freedom, p > 0.001) and no coefficient may be more than 4 standard errors off. Across seeds 2–5 the z-scores look standard normal (largest |z| = 2.7).
- **Frequency check:** the realized prepayment rate matches the mean true SMM within 4 standard errors.
- **Benchmark sanity:** fitting PSA to a panel built from 250 PSA returns exactly 250; a constant score has AUC 0.5.
- **Projection:** the first projected month equals the hazard computed directly; lower rates prepay faster than higher rates in every month.
- **Loader:** files in the Freddie Mac layout with a masked first-month UPB, an ARM and a missing FICO are built into a panel and checked line by line.

## Results (synthetic tape, seed 0/1)

4,000 loans, 236,230 loan-months, 2,083 prepayments. Training periods 1–108, test 109–144.

| Model | RMSE CPR | Mean error | Prepaid balance error | AUC |
|---|---|---|---|---|
| Logistic model | 2.4% | +1.1% | +8.0% | 0.694 |
| Constant CPR (8.8%) | 8.2% | −5.2% | −40.7% | 0.500 |
| PSA 215 | 7.2% | −2.6% | −23.2% | 0.512 |

The model tracks both refinancing waves in the test period; the benchmarks cannot because they do not see rates. It runs about 8% fast overall because the training years had few deep-in-the-money loans, so the high end of the S-curve is partly extrapolated (visible above +1pp incentive in `s_curve.png`).

Prepayment risk on the surviving pool ($722m, 6.61% WAC, 5.96% net coupon):

| Shift | Year-1 CPR | WAL | MBS price | Fixed cash flow price |
|---|---|---|---|---|
| −200bp | 44.2% | 3.1 | 105.19 | 111.95 |
| −100bp | 16.1% | 6.0 | 104.57 | 105.67 |
| 0 | 8.3% | 7.5 | 100.00 | 100.00 |
| +100bp | 5.5% | 8.7 | 94.21 | 94.86 |
| +200bp | 4.6% | 9.5 | 88.28 | 90.18 |

Effective convexity is −123 for the MBS against +53 for the fixed cash flows: price compression in a rally and extension in a sell-off.

## Assumptions and limitations

- **Synthetic data validates the pipeline, not the model.** The fitted model is correctly specified for the synthetic tape, so it is expected to beat the benchmarks. The real test is the Freddie Mac backtest.
- **Full payoffs only:** curtailments (partial prepayments) are ignored.
- **Defaults are not modelled:** loans leaving through credit events are exposure but not prepayments (deck slide 24 treats agency buyouts as prepayments to the investor).
- **No home prices or unemployment:** cumulative HPA / mark-to-market LTV (slides 23, 31) and employment (slide 21) need external series; original LTV is used.
- **Single rate driver:** flat parallel shifts of one mortgage rate; no rate model or OAS.
- **No geography or state effects** (slide 34).

## How to run

```
pip install -r requirements.txt
python test_prepay_conventions.py   # expect: All 9 tests passed
python test_prepay_model.py         # expect: All 12 tests passed
python test_freddie_loader.py       # expect: All 9 tests passed
python main.py                      # about 45 seconds; writes three charts
```

To run on real data, download the sample files (`sample_orig_YYYY.txt`, `sample_perf_YYYY.txt`) from Freddie Mac's Single-Family Loan-Level Dataset (free registration) and `MORTGAGE30US.csv` from FRED (fred.stlouisfed.org/series/MORTGAGE30US), put them in a `data/` folder, and set `use_freddie_data = True` in `main.py`. The `data/` folder is excluded by `.gitignore` because Freddie Mac's terms do not allow redistributing the files.

Requires Python 3.10+, pandas, numpy, numpy-financial, scipy, statsmodels and matplotlib.
