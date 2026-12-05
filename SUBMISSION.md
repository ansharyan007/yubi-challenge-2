# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

| Field | Value |
| --- | --- |
| Candidate Name | Ansh Aryan |
| Institution & Roll Identifier | Vellore Institute of Technology, Chennai · 23BAI1043 |
| GitHub Repository Link | https://github.com/ansharyan007/yubi-challenge-2 |
| Target Commit Hash | Exact SHA provided to the campus coordinator |

## 1. Problem Definition

Estimate a fixed-rate, non-callable USD corporate bond's clean price per USD 100 face value at an as-of timestamp. Return a nominal 90% prediction interval or an explicit abstention. Evaluation predicts each transaction immediately before execution. The next observable execution price is a proxy for fair value and also reflects liquidity and execution effects.

## 2. Solution Approach with Use Case

Supply bond terms, trades, benchmark rates, and ordered queries as CSVs. The engine uses published observations to produce a model estimate from own-bond history. For example, synthetic bond B0000 has no trades, so its query uses comparable bonds and the separately calibrated peer interval. Queries without enough evidence return a reason.

## 3. User Interface Design

`make run` builds and runs the batch demo, writing predictions and evaluation metrics under `output/demo/`. The `predict` command accepts the four external CSVs and produces one row per query in input order.

## 4. System Architecture & Technical Approach

Publication-time indexes use binary search and keep the latest execution seen at each publication. The baseline uses the last own price or the median of the latest trades from at least two other active, same-sector bonds within two years' remaining maturity and a 60-day lookback. Histogram gradient boosting predicts a residual from the own price using coupon, maturity, last price and age, peer price, and interpolated rates and changes. Missing features use native NaN handling.

Demo boundaries split distinct execution timestamps 60/20/20. Only labels published before each window closes can enter fitting or calibration. Each route uses its own sorted absolute errors at rank ⌈0.90(n+1)⌉. Fewer than nine scores trigger abstention. Nominal coverage relies on exchangeability of future and calibration errors within a route, which time dependence and regime changes can undermine.

## 5. Invariants, Concurrency & Edge Conditions

Only observations published strictly before the query enter features. The target and same-timestamp trades are hidden. Exact duplicate trades collapse and conflicting IDs fail validation. Unknown, unissued, and matured bonds receive explicit reasons. Successful intervals are finite and ordered. Inference reads a frozen fit, runs in batches, and uses one numerical worker. Fifteen automated tests passed.

## 6. Empirical Benchmarks & Performance Metrics

Synthetic seed 2025 generated 96 bonds, 3,913 trades, 1,440 rate quotes, and 1,000 queries. Calibration used 797 model and 17 peer scores. On 930 shared test trades, baseline MAE was **1.176** and model MAE was **0.776** price points per 100.

| Test group | Intervals | Abstentions | Coverage | Mean width |
| --- | ---: | ---: | ---: | ---: |
| Overall | 935 | 0 | 80.0% | 1.59 |
| ≤7 days | 805 | 0 | 83.1% | 1.32 |
| 8–30 days | 106 | 0 | 56.6% | 1.32 |
| >30 days | 19 | 0 | 73.7% | 1.32 |
| No history | 5 | 0 | 100.0% | 52.06 |
| 120 bp shock (August 8–21) | 275 | 0 | 70.5% | 1.32 |

The peer interval is wide and its test group is small. Overall and shock coverage fell below the nominal target.

Windows 11, Intel Core i7-12650H, Python 3.12.10, NumPy 2.2.6, pandas 2.3.3, and scikit-learn 1.7.2. In-memory batch inference reached **30,283 queries/s**. Serial single-query p95 was **5.24 ms**. The Python demo process took **5.47 s** with dependencies already installed, including startup, CSV I/O, evaluation, and latency probes. Container execution and build-cache timing are unverified.

## 7. Trade-Off Analysis & Scalability Limits

At 10× (960 bonds, 40,827 trades, 1,440 rate quotes, 10,000 queries), throughput dropped to 3,545 queries/s and serial p95 rose to 7.20 ms. The full process took 57.39 s, including the serial probe, which took 32.46 s. A separate profile of 1,000 feature requests attributed 0.152 of 0.199 s to peer selection. Process queries in chronological batches and share the active peer-price state across queries with the same timestamp and sector, excluding the target from the median.

## 8. AI Assistance Audit Log

OpenAI Codex generated and tested the implementation. Its first CSV reader assumed pandas would reject an extra unnamed field. A regression test showed pandas silently accepted the malformed query row. The fix uses strict CSV parsing and checks row width against the header. The regression and full suite passed.
