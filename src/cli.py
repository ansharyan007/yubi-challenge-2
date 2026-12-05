"""Batch entry point for external valuation and reproducible synthetic benchmarks."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .market import SCHEMAS, read_inputs, utc
from .synthetic import SHOCK, generate, write_csv
from .valuation import OUTPUT_COLUMNS, backtest, fit_for_queries


def write_results(path, queries, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, OUTPUT_COLUMNS, (result.row(query) for query, result in zip(queries, results)))


def run_demo(args):
    start = perf_counter()
    directory = args.output
    size = (960 if args.command == "benchmark" else 96) if args.size is None else args.size
    query_count = (10_000 if args.command == "benchmark" else 1_000) if args.queries is None else args.queries
    if size < 24 or query_count < 1:
        raise ValueError("synthetic runs require at least 24 bonds and one query")
    samples = directory / "sample"
    generate(samples, seed=args.seed, size=size, query_count=query_count)
    market, queries = read_inputs(*(samples / f"{name}.csv" for name in SCHEMAS))
    engine, metrics = backtest(market, SHOCK)

    tick = perf_counter()
    predictions = engine.predict(queries)
    batch_seconds = perf_counter() - tick
    write_results(directory / "predictions.csv", queries, predictions)
    metrics.update({
        "dataset": "synthetic", "seed": args.seed, "bonds": len(market.bonds),
        "shock_start": utc(SHOCK[0]), "shock_end_exclusive": utc(SHOCK[1]),
        "trades": len(market.trades), "rate_rows": sum(len(times) for times, _ in market.rates.values()),
        "queries": len(queries), "batch_seconds": batch_seconds,
        "batch_queries_per_second": len(queries) / batch_seconds,
        "query_status_counts": dict(Counter(result.status for result in predictions)),
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        **engine.timings,
    })
    # Record the demo pipeline before the separate serial latency probe.
    metrics["pipeline_seconds"] = perf_counter() - start
    latencies = []
    for query in queries:
        tick = perf_counter()
        engine.predict([query])
        latencies.append((perf_counter() - tick) * 1_000)
    metrics["p95_per_query_ms"] = float(np.percentile(latencies, 95))
    metrics["entrypoint_work_seconds"] = perf_counter() - start
    encoded = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    (directory / "metrics.json").write_text(encoded, encoding="utf-8")
    print(encoded, end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict", help="fit as of the first query and value an external batch")
    for name in SCHEMAS:
        predict.add_argument(f"--{name}", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    for name in ("demo", "benchmark"):
        command = sub.add_parser(name)
        command.add_argument("--seed", type=int, default=2025)
        command.add_argument("--size", type=int)
        command.add_argument("--queries", type=int)
        command.add_argument("--output", type=Path, default=Path("output") / name)
    args = parser.parse_args(argv)
    try:
        with threadpool_limits(limits=1):
            if args.command == "predict":
                market, queries = read_inputs(*(getattr(args, name) for name in SCHEMAS))
                engine = fit_for_queries(market, queries)
                write_results(args.output, queries, engine.predict(queries))
            else:
                run_demo(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
