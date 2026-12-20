"""Time the window count features in pandas and in Spark on the real data.

Usage: python -m riskplatform.benchmark --rows 100000 1000000 5078345

Each size takes the earliest N transactions and writes them to Parquet once.
Both libraries then read that same file and compute the same three features,
so neither gets a head start. Spark runs in local mode on this one machine.
"""

import argparse
import statistics
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from riskplatform.features import add_features
from riskplatform.ingest import TRANSACTIONS
from riskplatform.pandas_features import WINDOWS, add_count_features
from riskplatform.session import get_spark

NAMES = list(WINDOWS)
KEYS = ["from_bank", "from_account", "to_bank", "to_account", "event_ts"]
SPARK_COLUMNS = KEYS + [
    "amount_paid", "amount_received", "payment_currency", "receiving_currency",
]


def run_pandas(path: str) -> dict[str, int]:
    result = add_count_features(pd.read_parquet(path, columns=KEYS))
    return {name: int(result[name].sum()) for name in NAMES}


def run_spark(spark, path: str) -> dict[str, int]:
    # Summing forces Spark to compute every row; it skips the unused features.
    sums = add_features(spark.read.parquet(path)).agg(
        *[F.sum(name).alias(name) for name in NAMES]
    )
    return sums.first().asDict()


def median_seconds(run, repeats: int) -> tuple[float, dict[str, int]]:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        sums = run()
        times.append(time.perf_counter() - start)
    return statistics.median(times), sums


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[100_000, 1_000_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warehouse", default="warehouse")
    parser.add_argument("--out", default="data/benchmark")
    args = parser.parse_args()

    spark = get_spark(args.warehouse)
    spark.sparkContext.setLogLevel("ERROR")
    paths = {}
    for rows in args.rows:
        paths[rows] = str(Path(args.out, f"rows_{rows}").resolve())
        (
            spark.table(TRANSACTIONS).orderBy("event_ts").limit(rows)
            .select(*SPARK_COLUMNS).write.mode("overwrite").parquet(paths[rows])
        )
    run_spark(spark, paths[args.rows[0]])  # warm up the JVM, not timed

    print("| rows | pandas (s) | Spark (s) | same answers |")
    print("|---:|---:|---:|:---:|")
    for rows, path in paths.items():
        pandas_s, pandas_sums = median_seconds(lambda: run_pandas(path), args.repeats)
        spark_s, spark_sums = median_seconds(lambda: run_spark(spark, path), args.repeats)
        same = "yes" if pandas_sums == spark_sums else f"NO {pandas_sums} {spark_sums}"
        print(f"| {rows:,} | {pandas_s:.1f} | {spark_s:.1f} | {same} |", flush=True)
    spark.stop()
