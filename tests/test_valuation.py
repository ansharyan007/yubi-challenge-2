import csv
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.market import DAY, SCHEMAS, Bond, Market, Query, Trade, read_inputs, stamp, utc
from src.synthetic import generate, write_csv
from src.valuation import INVALID, INSUFFICIENT, MODEL, PEER, Engine, fit_for_queries, half_width


BASE = stamp("2025-01-01", date=True)
MATURE = BASE + 365 * DAY


def bond(bond_id="A", sector="Tech", issue=BASE - DAY, maturity=MATURE):
    return Bond(bond_id, f"issuer-{bond_id}", sector, 5, issue, maturity)


def trade(trade_id, bond_id, day, price, published=None):
    return Trade(trade_id, bond_id, BASE + day * DAY,
                 BASE + (day if published is None else published) * DAY, price)


def test_future_trades_rates_and_delays_leave_earlier_prediction_identical():
    bonds = {item.bond_id: item for item in [bond(), bond("B"), bond("C"), bond("D")]}
    old = [trade("B1", "B", 1, 90), trade("C1", "C", 1, 110)]
    future = [trade("B2", "B", 5, 41), trade("C2", "C", 2, 42, published=6),
              trade("D1", "D", 4, 43)]
    rates = {(2, BASE): 4.25}
    earlier = BASE + 4 * DAY
    query = Query("Q", "A", utc(earlier), earlier)
    for trades, curve in [(old, rates), (old + future, rates | {(2, earlier): 9.5})]:
        market = Market(bonds, trades, curve)
        feature = market.features("A", earlier)
        assert feature.peer_price == 100
        assert feature.values[4] == 4.25
        engine = Engine(market).fit(earlier, earlier)
        engine.widths[PEER] = 3
        result = engine.predict([query])[0]
        assert (result.status, result.point, result.lower, result.upper) == (PEER, 100, 97, 103)


def test_late_revisions_select_latest_execution_and_same_timestamp_is_hidden():
    bonds = {item.bond_id: item for item in [bond(), bond("B"), bond("C")]}
    trades = [trade("a-old", "A", 1, 11, published=4), trade("a-seen", "A", 2, 99),
              trade("target", "A", 5, 10), trade("z-same-time", "A", 5, 12),
              trade("b-old", "B", 2, 102), trade("b-now", "B", 5, 1),
              trade("c-old", "C", 2, 104)]
    market = Market(bonds, trades, {})
    feature = market.features("A", BASE + 5 * DAY)
    assert (feature.own_price, feature.age, feature.peer_price) == (99, 3, 103)
    assert market.features("B", BASE + 5 * DAY).own_price == 102
    assert market.features("A", BASE + 5 * DAY + 1).own_price == 12


def test_peer_rules_exclude_self_other_sectors_maturity_and_stale_trades():
    bonds = {item.bond_id: item for item in [
        bond(), bond("B"), bond("C", "Other"), bond("D", maturity=MATURE + 800 * DAY),
        bond("E", issue=BASE - 80 * DAY), bond("F", maturity=BASE + DAY),
    ]}
    trades = [trade("a", "A", 0, 99), trade("b", "B", 0, 101), trade("c", "C", 0, 102),
              trade("d", "D", 0, 103), trade("e", "E", -61, 104), trade("f", "F", 0, 105)]
    market = Market(bonds, trades, {})
    assert market.features("A", BASE + DAY).peer_price is None


def test_rate_interpolation_applies_strict_publication_and_missingness():
    as_of = BASE + 8 * DAY
    rates = {(0.5, BASE): 3, (1.5, BASE): 5, (0.5, as_of): 99}
    market = Market({"A": bond()}, [], rates)
    assert market.benchmark_rate(1, as_of) == 4
    assert market.benchmark_rate(2, as_of) == 5
    assert math.isnan(market.benchmark_rate(1, BASE))
    features = Market({"A": bond()}, [], {}).features("A", as_of)
    assert all(math.isnan(features.values[i]) for i in range(2, 8))


def test_conformal_rank_and_route_specific_sparse_scores():
    assert half_width(range(1, 11)) == 10
    assert half_width([2] * 9) == 2
    assert half_width([2] * 8) is None
    assert half_width([]) is None

    bonds = {key: bond(key) for key in ["A", "B", "C"]}
    market = Market(bonds, [trade("b", "B", 1, 90), trade("c", "C", 1, 110)], {})
    as_of = BASE + 2 * DAY
    engine = Engine(market).fit(as_of, as_of)
    engine.widths[MODEL] = 1
    [result] = engine.predict([Query("Q", "A", "", as_of)])
    assert (result.status, result.reason, result.point) == (
        INSUFFICIENT, "insufficient_calibration_peer_fallback", None)
    engine.widths[PEER] = 5
    assert engine.predict([Query("Q", "A", "", as_of)])[0].upper == 105


def test_only_labels_published_before_each_boundary_affect_fit():
    bonds = {"A": bond()}
    trades = [trade(str(day), "A", day, 99 + day / 10) for day in range(47)]
    start = BASE + 30 * DAY
    freeze = BASE + 46 * DAY
    # Published exactly at the first boundary, or after the second boundary.
    delayed = [trade("late-train", "A", 5, 750, published=30),
               trade("late-cal", "A", 32, 850, published=47)]
    with threadpool_limits(1):
        first = Engine(Market(bonds, trades, {})).fit(start, freeze)
        second = Engine(Market(bonds, trades + delayed, {})).fit(start, freeze)
        assert first.calibration_counts == second.calibration_counts == {MODEL: 16, PEER: 0}
        assert first.widths == second.widths
        query = Query("Q", "A", "", freeze)
        assert first.predict([query]) == second.predict([query])
        [result] = first.predict([query])
        assert result.status == MODEL
        assert all(math.isfinite(value) for value in [result.lower, result.point, result.upper])
        assert result.lower <= result.point <= result.upper


def test_external_snapshot_ignores_later_prices_for_training():
    as_of = BASE + 85 * DAY
    data = [trade(str(day), "A", day, 80 + day / 10) for day in range(80)]
    future = trade("unavailable", "A", 10, 1000, published=90)
    query = Query("Q", "A", utc(as_of), as_of)
    with threadpool_limits(1):
        result = fit_for_queries(Market({"A": bond()}, data, {}), [query]).predict([query])
        changed = fit_for_queries(Market({"A": bond()}, data + [future], {}), [query]).predict([query])
    assert result == changed
    assert result[0].status == MODEL


def fixture_files(path):
    path.mkdir(exist_ok=True)
    paths = {name: path / f"{name}.csv" for name in SCHEMAS}
    write_csv(paths["bonds"], SCHEMAS["bonds"],
              [("A", "Issuer", "Tech", 5, "2025-01-01", "2025-02-01")])
    write_csv(paths["trades"], SCHEMAS["trades"], [])
    write_csv(paths["rates"], SCHEMAS["rates"], [])
    write_csv(paths["queries"], SCHEMAS["queries"], [])
    return paths


def test_no_peers_unknown_unissued_mature_and_invalid_query_order(tmp_path):
    paths = fixture_files(tmp_path)
    write_csv(paths["queries"], SCHEMAS["queries"], [
        ("z", "A", "2025-01-01T00:00:00Z"), ("1", "unknown", "2025-01-15T00:00:00Z"),
        ("2", "A", "2024-12-31T23:59:59.999999999Z"), ("3", "A", "2025-02-01T00:00:00Z"),
        ("4", "A", "2025-02-30T00:00:00Z"), ("5", "A", "2025-01-02T00:00:00"),
    ])
    market, queries = read_inputs(*paths.values())
    items = fit_for_queries(market, queries).predict(queries)
    assert [query.query_id for query in queries] == ["z", "1", "2", "3", "4", "5"]
    assert [(item.status, item.reason, item.point) for item in items] == [
        (INSUFFICIENT, "no_recent_peers", None), (INVALID, "unknown_bond", None),
        (INVALID, "unissued_bond", None), (INVALID, "matured_bond", None),
        (INVALID, "invalid_timestamp", None), (INVALID, "invalid_timestamp", None),
    ]


def test_exact_trade_duplicates_collapse_and_conflicts_raise(tmp_path):
    paths = fixture_files(tmp_path)
    original = ("T", "A", "2025-01-02T00:00:00Z", "2025-01-02T00:00:00Z", 99)
    write_csv(paths["trades"], SCHEMAS["trades"], [original, original])
    market, _ = read_inputs(*paths.values())
    assert len(market.trades) == 1
    write_csv(paths["trades"], SCHEMAS["trades"], [original, (*original[:-1], 100)])
    with pytest.raises(ValueError, match="duplicate key"):
        read_inputs(*paths.values())


@pytest.mark.parametrize("kind,header,row,message", [
    ("bonds", ("bond_id",), (), "missing columns"),
    ("bonds", SCHEMAS["bonds"], ("A", "I", "S", "nan", "2025-01-01", "2025-01-02"), "non-finite"),
    ("rates", SCHEMAS["rates"], (1, "inf", "2025-01-01T00:00:00Z"), "non-finite"),
    ("rates", SCHEMAS["rates"], (1, 3, "not a date"), "ISO UTC timestamp"),
    ("queries", SCHEMAS["queries"], ("Q", "A", "bad", "extra"), "wrong number of fields"),
])
def test_schema_validation(tmp_path, kind, header, row, message):
    paths = fixture_files(tmp_path)
    write_csv(paths[kind], header, [row] if row else [])
    with pytest.raises(ValueError, match=message):
        read_inputs(*paths.values())


def test_seed_and_cli_reproduce_csv_predictions(tmp_path):
    outputs = []
    for name in ("first", "second"):
        directory = tmp_path / name
        generate(directory, seed=7, size=48, query_count=40)
        args = [part for schema in SCHEMAS
                for part in (f"--{schema}", str(directory / f"{schema}.csv"))]
        destination = directory / "result.csv"
        subprocess.run([sys.executable, "-m", "src.cli", "predict", *args,
                        "--output", str(destination)], check=True, cwd=Path(__file__).parents[1])
        outputs.append(destination.read_bytes())
    assert outputs[0] == outputs[1]
    with destination.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40 and rows[0]["query_id"] == "Q000000"
    assert any(row["status"] == MODEL for row in rows)
    assert all(np.isfinite(float(row["estimated_price"])) for row in rows if row["estimated_price"])
