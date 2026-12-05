"""Seeded synthetic corporate-bond data for demos and workload tests."""

import csv
from datetime import date
from pathlib import Path

import numpy as np

from .market import DAY, SCHEMAS, stamp, utc


DAYS = 240
EPOCH = stamp("2025-01-01", date=True)
SHOCK = (EPOCH + 219 * DAY, EPOCH + 233 * DAY)
HOUR = DAY // 24


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def generate(directory, *, seed, size, query_count):
    rng = np.random.default_rng(seed)
    sectors = ("Financials", "Industrials", "Utilities", "Technology")
    tenors = np.array([0.5, 1, 2, 5, 10, 20])
    days = np.arange(DAYS)
    market_rate = (3.8 + np.cumsum(rng.normal(0, 0.045, DAYS))
                   + np.where((219 <= days) & (days < 233), 1.2, 0))
    rates = [
        (tenor, round(level + 0.24 * np.log1p(tenor), 6), utc(EPOCH + day * DAY + 8 * HOUR))
        for day, level in enumerate(market_rate) for tenor in tenors
    ]
    bonds, trades = [], []
    for index in range(size):
        bond_id = f"B{index:04d}"
        sector = sectors[index % len(sectors)]
        issuer = f"I{index % 32:02d}"
        issue = date(2019 + index % 5, 1 + index % 12, 1)
        maturity = date(2027 + index % 9, 6, 1)
        coupon = round(float(rng.uniform(3, 8)), 3)
        bonds.append((bond_id, issuer, sector, coupon, issue.isoformat(), maturity.isoformat()))
        if index == 0:
            continue  # Active bond with no trades anywhere in the sample.
        frequency = (0.52, 0.23, 0.09, 0.025)[(index // 4) % 4]
        # Two entry cohorts exercise the peer route in calibration and later evaluation.
        first_day = int(rng.integers(148, 175)) if index % 5 == 0 else 0
        if index % 17 == 0:
            first_day = int(rng.integers(195, 225))
        spread = 0.65 + 0.15 * (index % 4) + 0.035 * (index % 32) + rng.uniform(-0.2, 0.2)
        term = (maturity - date(2025, 1, 1)).days / 365.25
        for day in np.flatnonzero(rng.random(DAYS) < frequency):
            if day < first_day:
                continue
            remaining = term - day / 365.25
            ytm = market_rate[day] + 0.24 * np.log1p(remaining) + spread
            periods = 2 * remaining
            discount = (1 + ytm / 200) ** -periods
            price = 100 * discount + coupon / 2 * (1 - discount) / (ytm / 200)
            price += rng.normal(0, 0.26)
            delay = int(rng.choice([0, 1, 5, 26, 72], p=[0.38, 0.40, 0.15, 0.05, 0.02]))
            execution = EPOCH + int(day) * DAY + 12 * HOUR
            trades.append((f"T{len(trades):07d}", bond_id, utc(execution),
                           utc(execution + delay * HOUR), round(price, 6)))
    queries = [("Q000000", "B0000", utc(EPOCH + 225 * DAY + 18 * HOUR))]
    for index in range(1, query_count):
        day = int(rng.integers(198, DAYS))
        bond_id = f"B{int(rng.integers(size)):04d}"
        queries.append((f"Q{index:06d}", bond_id, utc(EPOCH + day * DAY + 18 * HOUR)))

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for kind, rows in zip(SCHEMAS, (bonds, trades, rates, queries)):
        write_csv(directory / f"{kind}.csv", SCHEMAS[kind], rows)
