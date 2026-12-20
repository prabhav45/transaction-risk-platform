"""Load one raw CSV into Iceberg.

Usage: python -m riskplatform.ingest data/raw/sample.csv

Safe to re-run: each run atomically replaces that file's rows in each table.
"""

import argparse
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from riskplatform.session import get_spark
from riskplatform.transform import RAW_SCHEMA, parse, split

TRANSACTIONS = "risk.bronze.transactions"
REJECTS = "risk.bronze.rejects"


def replace_source(df: DataFrame, table: str, source: str, partitions: list[str]) -> None:
    """Replace every row previously loaded from `source`."""
    spark = df.sparkSession
    df = df.withColumn("source_file", F.lit(source))
    if not spark.catalog.tableExists(table):
        columns = ", ".join(f"{f.name} {f.dataType.simpleString()}" for f in df.schema)
        spark.sql(
            f"CREATE TABLE {table} ({columns}) USING iceberg "
            f"PARTITIONED BY ({', '.join(partitions)})"
        )
    df.writeTo(table).overwrite(F.col("source_file") == source)


def ingest(spark: SparkSession, path: str) -> dict[str, int]:
    source = Path(path).name
    raw = spark.read.csv(path, schema=RAW_SCHEMA, header=True)
    valid, rejected = split(parse(raw))

    spark.sql("CREATE NAMESPACE IF NOT EXISTS risk.bronze")
    replace_source(valid, TRANSACTIONS, source, ["source_file", "event_date"])
    replace_source(rejected, REJECTS, source, ["source_file"])

    mine = F.col("source_file") == source
    return {
        "valid": spark.table(TRANSACTIONS).where(mine).count(),
        "rejected": spark.table(REJECTS).where(mine).count(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--warehouse", default="warehouse")
    args = parser.parse_args()

    spark = get_spark(args.warehouse)
    spark.sparkContext.setLogLevel("WARN")
    print(ingest(spark, args.path))
    spark.stop()
