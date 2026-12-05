# Yubi Engineering Campus Challenge — Problem 2

This batch tool estimates clean prices per USD 100 face value for fixed-rate, non-callable corporate bonds. It returns a nominal 90% prediction interval or a reason for abstaining. A later observed transaction is an evaluation proxy for an unobservable fair value. Trade execution prices can also reflect liquidity, trade size, and reporting effects.

## Run

```sh
make run
make test
make benchmark
```

With Docker and Make installed, these commands build the digest-pinned image and run the demo, tests, or separate 10× workload. The demo writes `output/demo/predictions.csv`, `output/demo/metrics.json`, and the four generated CSVs under `output/demo/sample/`. The larger run writes equivalent artifacts to `output/benchmark/`. Runtime uses local input only. The initial Docker build needs to obtain the pinned image and Python wheels.

With Python 3.12, the equivalent entry points are:

```sh
python -m pip install --only-binary=:all: --no-deps -r requirements.lock
python -m src.cli demo
python -m pytest -q
python -m src.cli benchmark
```

An isolated virtual environment is recommended for the Python installation. Both synthetic commands accept `--seed`, `--size` (bond count, at least 24), `--queries` (query count), and `--output`. Defaults are seed 2025, 96 bonds and 1,000 queries for the demo, and 960 bonds and 10,000 queries for the benchmark.

## Value external data

```sh
python -m src.cli predict --bonds bonds.csv --trades trades.csv --rates rates.csv --queries queries.csv --output predictions.csv
```

| File | Required columns and units |
| --- | --- |
| `bonds.csv` | `bond_id,issuer,sector,coupon_pct,issue_date,maturity_date`. Use annual percentage points (e.g. `5` for 5%) and `YYYY-MM-DD` dates, with UTC midnight boundaries. |
| `trades.csv` | `trade_id,bond_id,trade_time,available_at,clean_price`. Clean price is positive and per 100 face value. Publication must be at or after execution. |
| `rates.csv` | `tenor_years,rate_pct,available_at`. Positive tenor in years and benchmark yield in percentage points. The pair (tenor, publication timestamp) is unique. |
| `queries.csv` | `query_id,bond_id,as_of`. One unique query ID per row. |

Supply only fixed-rate, non-callable USD corporate bonds. Timestamps require seconds and explicit UTC (`Z` or `+00:00`). Up to nine fractional digits are accepted. Columns may be reordered and extra named columns are ignored. Every row must match the header width. Bond, trade, and query keys cannot be blank. Repeated trade IDs with identical parsed fields collapse into one trade. Conflicting trade IDs and other duplicate keys reject the batch. Invalid bond, trade, or rate rows reject the batch. Invalid query timestamps and unknown, unissued, or matured bonds return one status row each. Issue midnight is inclusive and maturity midnight is exclusive.

## Output

`query_id,bond_id,as_of,estimated_price,lower_90,upper_90,last_trade_age_days,status,reason`

Rows preserve input order. Valid timestamps normalize to UTC and invalid ones echo the submitted text. Price fields use the input clean-price unit. Trade age is fractional days since the latest eligible execution and can be present for an abstention. Unavailable numbers are blank.

The default synthetic demo includes this query for a bond without any trades:

```csv
query_id,bond_id,as_of
Q000000,B0000,2025-08-14T18:00:00Z
```

Its emitted row uses the peer route:

```csv
query_id,bond_id,as_of,estimated_price,lower_90,upper_90,last_trade_age_days,status,reason
Q000000,B0000,2025-08-14T18:00:00Z,102.52347,76.4941335,128.5528065,,PEER_FALLBACK,
```

| Status | Meaning |
| --- | --- |
| `MODEL` | Own-bond history, a fitted regressor, and sufficient model-route calibration. |
| `PEER_FALLBACK` | No own history and sufficient comparable-bond evidence and peer-route calibration. |
| `INSUFFICIENT_DATA` | Missing peers, training, or route-specific calibration, or invalid arithmetic. The reason identifies the cause. |
| `INVALID_QUERY` | Invalid timestamp or unknown, unissued, or matured bond. |

## Architecture and evaluation

`CSV validation → publication-time indexes → as-of features → model or peers → route calibration → ordered CSV`

- Each feature sees only publications strictly before the query. Own history uses the latest eligible execution, breaking execution-time ties by greatest trade ID. Therefore, backtesting immediately before each target execution excludes the entire same-timestamp batch. Reporting delays are also enforced at fit and calibration boundaries.
- The baseline uses the last own price, else the median of the latest available trade from each comparable bond. A comparable is an active, different bond in the same sector, within two years of remaining maturity, with an eligible execution at most 60 days old. At least two distinct peers are required. Bond maturity differences equal remaining-maturity differences at the same as-of time.
- A fixed histogram gradient boosting regressor estimates the price change from the last own price. It uses coupon, remaining maturity (365.25-day years), own price and age, peer price, interpolated benchmark yield, and rate changes relative to seven days earlier and the last execution. The rate curve uses each tenor's latest known quote and holds the endpoints outside their range. Missing features use native NaN handling. Model fitting requires 20 own-history examples.
- The demo splits distinct execution timestamps 60/20/20. Train and calibration labels must be published before their respective end boundaries. The resulting model stays fixed during the test window, while newly published test-period trades can update features. External valuation freezes at the earliest valid query and splits prior observable execution times 75/25 into training and calibration. A batch with an early as-of can therefore have less training history than a later standalone query.
- For each route, sort calibration absolute errors and use rank `ceil(0.90 * (n + 1))` (one-based). If the rank exceeds the number of scores, the route abstains. Symmetric intervals represent uncertainty about execution prices. Coverage depends on how similar later errors are to calibration errors and is measured in age groups and during the synthetic shock. The age labels 8–30 and over 30 use exact fractional-day cutoffs of >7 to 30 and >30.
- Paired MAE uses the same test trades with model and own-price baseline estimates. Coverage and width use emitted intervals. Each group reports both emitted intervals and abstentions. Test trade prices are retrospective labels. The seeded generator includes multiple sectors, sparse trading, delayed reporting, and a temporary 120-basis-point market-rate shock.
