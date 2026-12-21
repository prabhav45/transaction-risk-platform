"""Checks that stop the pipeline when a day's data looks wrong.

Usage: python -m riskplatform.quality 2022-09-01.csv

Exits with an error if a check fails, so Airflow marks the task failed and
nothing downstream (like model scoring) uses bad data.
"""

import argparse
import sys

from pyspark.sql import functions as F

from riskplatform.features import FEATURES
from riskplatform.ingest import REJECTS, TRANSACTIONS
from riskplatform.session import get_spark

MAX_REJECT_SHARE = 0.01


def problems(valid: int, rejected: int, bronze_rows: int, feature_rows: int) -> list[str]:
    """Return what is wrong; an empty list means the day passed."""
    found = []
    if valid == 0:
        found.append("no valid rows were loaded for this file")
    if rejected > MAX_REJECT_SHARE * (valid + rejected):
        found.append(f"{rejected} of {valid + rejected} rows rejected (limit {MAX_REJECT_SHARE:.0%})")
    if feature_rows != bronze_rows:
        found.append(f"features table has {feature_rows} rows, transactions has {bronze_rows}")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="file name as loaded, e.g. 2022-09-01.csv")
    parser.add_argument("--warehouse", default="warehouse")
    args = parser.parse_args()

    spark = get_spark(args.warehouse)
    spark.sparkContext.setLogLevel("ERROR")
    mine = F.col("source_file") == args.source
    counts = {
        "valid": spark.table(TRANSACTIONS).where(mine).count(),
        "rejected": spark.table(REJECTS).where(mine).count(),
        "bronze_rows": spark.table(TRANSACTIONS).count(),
        "feature_rows": spark.table(FEATURES).count(),
    }
    spark.stop()
    print(counts)
    found = problems(**counts)
    for problem in found:
        print(f"FAILED: {problem}")
    sys.exit(1 if found else 0)
