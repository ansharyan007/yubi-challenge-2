"""Strict CSV validation and point-in-time feature lookup."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
import math
import re

import numpy as np
import pandas as pd


DAY = 86_400_000_000_000
YEAR = 365.25 * DAY
TWO_YEARS = int(2 * YEAR)
SCHEMAS = {
    "bonds": ("bond_id", "issuer", "sector", "coupon_pct", "issue_date", "maturity_date"),
    "trades": ("trade_id", "bond_id", "trade_time", "available_at", "clean_price"),
    "rates": ("tenor_years", "rate_pct", "available_at"),
    "queries": ("query_id", "bond_id", "as_of"),
}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|\+00:00)"
)


def stamp(value, *, date=False):
    if not (DATE if date else TIMESTAMP).fullmatch(value):
        raise ValueError(f"expected {'ISO date' if date else 'ISO UTC timestamp'}: {value!r}")
    return pd.Timestamp(value).value


def utc(ticks):
    return pd.Timestamp(ticks, unit="ns", tz="UTC").isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer: str
    sector: str
    coupon: float
    issue: int
    maturity: int


@dataclass(frozen=True)
class Trade:
    trade_id: str
    bond_id: str
    time: int
    available: int
    price: float


@dataclass(frozen=True)
class Query:
    query_id: str
    bond_id: str
    raw_time: str
    time: int | None


def required(value):
    if not value.strip():
        raise ValueError("empty identifier or category")
    return value


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite number: {value!r}")
    return number


def numeric(value, *, minimum, strict=False):
    number = finite(value)
    if number < minimum or (strict and number == minimum):
        raise ValueError(f"out-of-domain number: {value!r}")
    return number


def parse_bond(bond_id, issuer, sector, coupon, issue, maturity):
    row = Bond(required(bond_id), required(issuer), required(sector),
               numeric(coupon, minimum=0), stamp(issue, date=True), stamp(maturity, date=True))
    if row.issue >= row.maturity:
        raise ValueError("issue_date must precede maturity_date")
    return row.bond_id, row


def parse_trade(trade_id, bond_id, time, available, price):
    row = Trade(required(trade_id), required(bond_id), stamp(time), stamp(available),
                numeric(price, minimum=0, strict=True))
    if row.available < row.time:
        raise ValueError("available_at precedes trade_time")
    return row.trade_id, row


def parse_rate(tenor, rate, available):
    return (numeric(tenor, minimum=0, strict=True), stamp(available)), finite(rate)


def parse_query(query_id, bond_id, raw_time):
    try:
        time = stamp(raw_time)
    except (ValueError, OverflowError):
        time = None
    return required(query_id), Query(query_id, bond_id, raw_time, time)


def read_rows(path, kind, parse, *, deduplicate=False):
    columns = SCHEMAS[kind]
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader, [])
            missing = set(columns).difference(header)
            if missing:
                raise ValueError(f"missing columns {', '.join(sorted(missing))}")
            if len(header) != len(set(header)) or any(not name for name in header):
                raise ValueError("empty or duplicate column name")
            positions = [header.index(column) for column in columns]
            for values in reader:
                if not values:
                    continue
                if len(values) != len(header):
                    raise ValueError(f"wrong number of fields (expected {len(header)})")
                key, row = parse(*(values[position] for position in positions))
                if key in rows and (not deduplicate or rows[key] != row):
                    raise ValueError(f"duplicate key {key!r}")
                rows[key] = row
        except (csv.Error, ValueError, OverflowError) as exc:
            raise ValueError(f"{kind} row {reader.line_num}: {exc}") from exc
    return rows


def read_inputs(bonds, trades, rates, queries):
    bonds = read_rows(bonds, "bonds", parse_bond)
    trades = read_rows(trades, "trades", parse_trade, deduplicate=True).values()
    rates = read_rows(rates, "rates", parse_rate)
    queries = read_rows(queries, "queries", parse_query).values()
    for trade in trades:
        bond = bonds.get(trade.bond_id)
        if bond is None or not bond.issue <= trade.time < bond.maturity:
            raise ValueError(f"trades: {trade.trade_id!r} references an unknown or inactive bond")
    return Market(bonds, list(trades), rates), list(queries)


@dataclass(frozen=True)
class Features:
    values: tuple
    own_price: float | None
    peer_price: float | None
    age: float | None

    @property
    def baseline(self):
        return self.own_price if self.own_price is not None else self.peer_price


class Market:
    def __init__(self, bonds, trades, rates):
        self.bonds = bonds
        self.trades = trades
        peers = defaultdict(list)
        for bond in bonds.values():
            peers[bond.sector].append((bond.maturity, bond.bond_id))
        self.peers = {sector: tuple(zip(*sorted(rows))) for sector, rows in peers.items()}

        # The most recent execution can differ from the most recently published report.
        histories = defaultdict(list)
        for trade in sorted(trades, key=lambda row: (row.available, row.time, row.trade_id)):
            history = histories[trade.bond_id]
            if not history or (trade.time, trade.trade_id) > (history[-1].time, history[-1].trade_id):
                history.append(trade)
        self.history = {
            bond_id: ([trade.available for trade in rows], rows)
            for bond_id, rows in histories.items()
        }

        rate_history = defaultdict(list)
        for (tenor, available), rate in sorted(rates.items()):
            rate_history[tenor].append((available, rate))
        self.rates = {tenor: tuple(zip(*rows)) for tenor, rows in rate_history.items()}

    def reason(self, bond_id, as_of):
        if as_of is None:
            return "invalid_timestamp"
        bond = self.bonds.get(bond_id)
        if bond is None:
            return "unknown_bond"
        if as_of < bond.issue:
            return "unissued_bond"
        if as_of >= bond.maturity:
            return "matured_bond"
        return ""

    def last_trade(self, bond_id, as_of):
        history = self.history.get(bond_id)
        if history is None:
            return None
        index = bisect_left(history[0], as_of) - 1
        return history[1][index] if index >= 0 else None

    def peer_price(self, bond, as_of):
        maturities, ids = self.peers[bond.sector]
        start = bisect_left(maturities, max(as_of + 1, bond.maturity - TWO_YEARS))
        stop = bisect_right(maturities, bond.maturity + TWO_YEARS)
        prices = []
        for peer_id in ids[start:stop]:
            if peer_id == bond.bond_id:
                continue
            peer = self.last_trade(peer_id, as_of)
            if peer is not None and peer.time >= as_of - 60 * DAY:
                prices.append(peer.price)
        if len(prices) < 2:
            return None
        prices.sort()
        middle = len(prices) // 2
        if len(prices) % 2:
            return prices[middle]
        # Average without overflowing when both operands are large positive prices.
        return prices[middle - 1] / 2 + prices[middle] / 2

    def benchmark_rate(self, remaining, as_of):
        tenors, values = [], []
        for tenor, (times, rates) in self.rates.items():
            index = bisect_left(times, as_of) - 1
            if index >= 0:
                tenors.append(tenor)
                values.append(rates[index])
        return float(np.interp(remaining, tenors, values)) if values else np.nan

    def features(self, bond_id, as_of):
        bond = self.bonds[bond_id]
        own_trade = self.last_trade(bond_id, as_of)
        own_price = own_trade.price if own_trade else None
        age = (as_of - own_trade.time) / DAY if own_trade else None
        maturity = (bond.maturity - as_of) / YEAR
        peer_price = self.peer_price(bond, as_of)
        rate = self.benchmark_rate(maturity, as_of)
        rate_change = rate - self.benchmark_rate(maturity, as_of - 7 * DAY)
        rate_at_trade = self.benchmark_rate(maturity, own_trade.time) if own_trade else np.nan
        values = (bond.coupon, maturity, own_price, age, rate, rate_change,
                  rate - rate_at_trade, peer_price)
        return Features(tuple(value if value is not None and math.isfinite(value) else np.nan
                              for value in values), own_price, peer_price, age)
