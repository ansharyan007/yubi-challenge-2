"""Model, route-specific calibration, and chronological backtest."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .market import utc


MODEL = "MODEL"
PEER = "PEER_FALLBACK"
INSUFFICIENT = "INSUFFICIENT_DATA"
INVALID = "INVALID_QUERY"
SUCCESS = {MODEL, PEER}
OUTPUT_COLUMNS = ("query_id", "bond_id", "as_of", "estimated_price", "lower_90",
                  "upper_90", "last_trade_age_days", "status", "reason")


def half_width(errors):
    scores = sorted(errors)
    rank = math.ceil(0.90 * (len(scores) + 1))
    return scores[rank - 1] if rank <= len(scores) else None


@dataclass(frozen=True)
class Result:
    status: str
    reason: str = ""
    point: float | None = None
    lower: float | None = None
    upper: float | None = None
    age: float | None = None

    def row(self, query):
        return (query.query_id, query.bond_id,
                utc(query.time) if query.time is not None else query.raw_time,
                self.point, self.lower, self.upper, self.age, self.status, self.reason)


class Engine:
    def __init__(self, market):
        self.market = market
        self.model = None
        self.widths = {}
        self.calibration_counts = {}
        self.timings = {}

    def points(self, features):
        model_indices = [i for i, row in enumerate(features)
                         if row.own_price is not None and self.model is not None]
        output = [(PEER, row.peer_price) if row.own_price is None and row.peer_price is not None
                  else (INSUFFICIENT, None) for row in features]
        if model_indices:
            values = [features[i].values for i in model_indices]
            residuals = self.model.predict(values)
            for index, residual in zip(model_indices, residuals):
                point = features[index].own_price + float(residual)
                output[index] = (MODEL, point)
        return output

    def fit(self, calibration_start, freeze):
        # Each label must already be known by the boundary where it is consumed.
        train = [trade for trade in self.market.trades if trade.available < calibration_start]
        cal = [trade for trade in self.market.trades
               if calibration_start <= trade.time and trade.available < freeze]
        start = perf_counter()
        train_examples = []
        for trade in train:
            values = self.market.features(trade.bond_id, trade.time)
            if values.own_price is not None:
                train_examples.append((values.values, trade.price - values.own_price))
        cal_features = [self.market.features(trade.bond_id, trade.time) for trade in cal]
        self.timings["fit_feature_seconds"] = perf_counter() - start

        self.model = None
        start = perf_counter()
        if len(train_examples) >= 20:
            x, y = zip(*train_examples)
            self.model = HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=15,
                l2_regularization=1.0, early_stopping=False, random_state=0,
            ).fit(x, y)
        scores = {MODEL: [], PEER: []}
        for trade, (route, point) in zip(cal, self.points(cal_features)):
            if point is not None and math.isfinite(abs(trade.price - point)):
                scores[route].append(abs(trade.price - point))
        self.widths = {route: half_width(errors) for route, errors in scores.items()}
        self.calibration_counts = {route: len(errors) for route, errors in scores.items()}
        self.timings["model_calibration_seconds"] = perf_counter() - start
        self.freeze = freeze
        return self

    def result(self, route, point, feature):
        if point is None:
            reason = "no_recent_peers" if feature.own_price is None else "insufficient_training"
            return Result(INSUFFICIENT, reason, age=feature.age)
        width = self.widths.get(route)
        if width is None:
            return Result(INSUFFICIENT, f"insufficient_calibration_{route.lower()}", age=feature.age)
        lower, upper = point - width, point + width
        if not all(math.isfinite(value) for value in (point, lower, upper)):
            return Result(INSUFFICIENT, "nonfinite_estimate", age=feature.age)
        return Result(route, point=point, lower=lower, upper=upper, age=feature.age)

    def predict(self, queries):
        results = []
        features = []
        valid_indices = []
        for index, query in enumerate(queries):
            reason = self.market.reason(query.bond_id, query.time)
            if reason:
                results.append(Result(INVALID, reason))
            elif query.time < self.freeze:
                results.append(Result(INSUFFICIENT, "before_model_freeze"))
            else:
                results.append(None)
                valid_indices.append(index)
                features.append(self.market.features(query.bond_id, query.time))
        for index, row, (route, point) in zip(valid_indices, features, self.points(features)):
            results[index] = self.result(route, point, row)
        return results


def fit_for_queries(market, queries):
    valid = [query.time for query in queries if not market.reason(query.bond_id, query.time)]
    freeze = min(valid, default=0)
    times = sorted({trade.time for trade in market.trades if trade.available < freeze})
    calibration_start = times[3 * len(times) // 4] if times else freeze
    return Engine(market).fit(calibration_start, freeze)


def coverage(records):
    covered = [result for _, result in records if result.status in SUCCESS]
    hits = sum(result.lower <= trade.price <= result.upper for trade, result in records
               if result.status in SUCCESS)
    n = len(covered)
    return {
        "total": len(records), "n": n, "abstentions": len(records) - n,
        "coverage": hits / n if n else None,
        "mean_width": sum(result.upper - result.lower for result in covered) / n if n else None,
    }


def backtest(market, shock):
    times = sorted({trade.time for trade in market.trades})
    if len(times) < 5:
        raise ValueError("backtest needs at least five distinct transaction timestamps")
    calibration_start, freeze = times[3 * len(times) // 5], times[4 * len(times) // 5]
    engine = Engine(market).fit(calibration_start, freeze)
    test = [trade for trade in market.trades if trade.time >= freeze]
    start = perf_counter()
    features = [market.features(trade.bond_id, trade.time) for trade in test]
    engine.timings["test_feature_seconds"] = perf_counter() - start
    points = engine.points(features)
    paired = [(abs(trade.price - feature.baseline), abs(trade.price - point))
              for trade, feature, (route, point) in zip(test, features, points)
              if route == MODEL and math.isfinite(point)]
    results = [engine.result(route, point, feature)
               for feature, (route, point) in zip(features, points)]
    groups = {"overall": list(zip(test, results)), "up_to_7_days": [], "8_to_30_days": [],
              "over_30_days": [], "no_history": [], "shock": []}
    for trade, result in groups["overall"]:
        age = result.age
        if age is None:
            group = "no_history"
        elif age <= 7:
            group = "up_to_7_days"
        elif age <= 30:
            group = "8_to_30_days"
        else:
            group = "over_30_days"
        groups[group].append((trade, result))
        if shock[0] <= trade.time < shock[1]:
            groups["shock"].append((trade, result))
    return engine, {
        "calibration_start": utc(calibration_start), "model_freeze": utc(freeze),
        "calibration_counts": engine.calibration_counts, "shared_mae_n": len(paired),
        "baseline_mae": float(np.mean([a for a, _ in paired])) if paired else None,
        "model_mae": float(np.mean([b for _, b in paired])) if paired else None,
        "groups": {name: coverage(items) for name, items in groups.items()},
    }
