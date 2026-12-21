# Mortgage Prepayment (CPR/PSA) Modeling and Effective Duration

## What it is
A single reproducible Python script (`mbs_prepay.py`) that builds cash flows for a $100M pool of 30-year fixed mortgages (WAC 6.00%, net coupon 5.50%) under PSA benchmark speeds and under a rate-driven CPR model. It then prices the pool, measures effective duration and convexity by bump-and-reprice, compares with a non-prepayable amortizing bond and a fixed-PSA duration, and estimates OAS by Monte Carlo. All numbers below come from `results.json`, produced by one run (seed fixed, ~4 seconds).

## Scope / role
Solo project. I designed the prepayment model, wrote the code, ran it and interpreted the results. Data: FRED MORTGAGE30US (latest 7.03%, 2026-09-24) and DGS10 (5.18%, same date), fetched by curl into `data/`. Model parameters are my assumptions, not fitted to agency pool data.

Assumptions: rate-driven CPR = min(age/30,1) x [6% turnover + 40% x logistic(3.0 x (WAC - mortgage rate in % - 0.5))] x exp(-3 x cumulative fraction of original balance prepaid) (burnout). SMM = 1-(1-CPR)^(1/12). Treasury curve is FLAT at DGS10 (only the 10y point was pulled), continuous compounding; pool spread over Treasuries 100bp (assumed). Mortgage rate moves one-for-one with Treasuries (constant 185bp spread in the market base). Two bases: "market" (mortgage 7.03%, pool is out of the money by 103bp) and "ATM" (curve shifted down 103bp so mortgage rate = 6.00% = WAC), because the real market base is far from the refinancing region.

## Results (real numbers from the run)
- Verification: total principal paid equals $100,000,000 in all 10 cases (max error 1e-7 dollars); 0 CPR gross payment x 360 = interest + principal (residual 3e-6); zero-CPR prepayments = 0.
- WAL (WAM 360) vs PSA: 0 CPR 19.31y; 100 PSA 11.36y; 150 PSA 9.20y; 200 PSA 7.67y; 300 PSA 5.74y. WAM 300: 15.55 / 9.40 / 7.58 / 6.24 / 4.47y. First-12-month principal at 150 PSA: $3.16M (WAM 360).
- Price (% of par) ATM base: -300bp 121.24, 0bp 102.59, +300bp 80.59; non-prepayable amortizing bond 151.27 / 103.91 / 75.84. The MBS gains only 18.7 points in a 300bp rally vs 47.4 for the bullet-like amortizer (price compression).
- Effective duration ATM (+/-50bp): MBS 6.71, effective convexity -380 (negative); amortizing no-prepay bond 11.48, convexity +199; fixed 150 PSA 6.64, convexity +74 (positive, wrong sign). The 25bp bump gives 6.81 and -427, so convexity is bump-size sensitive.
- Market base (+/-50bp): MBS duration 8.46, convexity +110 (still positive because the pool is deep out of the money); no-prepay 10.80; fixed 150 PSA 6.35 (understates by 2.1 years). Negative convexity shows up in the price compression at -300bp (113.8 vs 132.0 for the amortizer), and WAL extension: WAL 11.7y at -100bp rising to 14.0y at +100bp and beyond.
- WAL vs rates, ATM: 7.4y at -300bp, 11.5y at 0, 14.0y at +300bp.
- Parameter sensitivity of ATM duration (+/-50bp): burnout 0 / 3 / 6 -> 4.17 / 6.71 / 8.00 years; refi_max 20% / 40% / 60% -> 7.52 / 6.71 / 6.15; logistic steepness k 1.5 / 3 / 6 -> 6.59 / 6.71 / 6.75 (duration barely moves, convexity does: -158 / -380 / -637).
- Monte Carlo OAS (6,000 antithetic paths, Vasicek a=0.10, sigma=1.0%, drift shift fitted so mean discount factors equal the flat curve; 10y mean-DF error 0): assumed quote = price at 100bp static spread. Market base: OAS 90.3bp, option cost 9.7bp, MC price stderr 0.10, MC effective duration 7.39. ATM base: OAS 74.1bp, option cost 25.9bp, MC duration 6.66, MC convexity -30.7.
- Empirical CPR vs rates: in the static sweep at ATM, 12-month average CPR is 7.55% at -100bp, 2.78% at 0 and 1.37% at +100bp (slope about -3.2 CPR points per +100bp within +/-100bp). Across MC paths (108,000 path-window observations) the regression slope of next-12-month CPR on the trailing 12-month rate change is -2.14 CPR points per +100bp, correlation -0.46.

## Tech and methods
Python (numpy, pandas, scipy brentq, matplotlib); amortization and PSA/SMM math; logistic refinancing S-curve with burnout; bump-and-reprice effective duration/convexity; Hull-White-style Monte Carlo with curve-fit drift and antithetic variates; OAS root-finding; FRED data via curl.

## Status
Complete and reproducible: `python3 mbs_prepay.py` regenerates `results.json`, `chart_price_vs_rates.png`, `chart_wal_vs_rates.png`.

## Honest limitations
- Prepayment parameters are stated assumptions, not calibrated to real pool data; the CPR/rate relationship is model-implied, not an empirical finding about actual borrowers. The "empirical" relationship in item 4 is on simulated paths only.
- Flat curve at 10y yield and a parallel-shift world; no curve twist, no mortgage-Treasury basis risk (spread fixed at 185bp).
- The market quote used for OAS is an assumption (price at 100bp spread), so the OAS values are illustrative; no real market price was used. Static-spread option cost is small in the market base because the option is out of the money.
- Turnover does not vary with rates; burnout is a simple exponential in cumulative prepayment; no seasonality, defaults, servicing/guarantee fees beyond the 50bp strip, or delay days.
- Convexity numbers depend on bump size (ATM: -427 at 25bp, -380 at 50bp) because the S-curve is steep near WAC. Single-factor short-rate model with a=0.10, sigma=1% chosen, not calibrated to swaption vols. The market-base MC convexity (+7.8) differs from the static one (+110) as MC averages over rate paths.
- WAM 300 PSA uses age = 60 + t (already fully ramped, 6% CPR from the start of the run).
