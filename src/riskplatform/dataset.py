"""Turn risk.silver.features into train, validation and test files for the models.

Usage: python -m riskplatform.dataset

- Drops rows after LAST_DAY. The few rows left there are mostly laundering,
  so a model could learn the date instead of the behavior.
- Splits by time: the earliest 60% of rows train, the next 20% validate and
  the last 20% test, so every model is judged on payments from its future.
"""

import argparse
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from riskplatform.features import FEATURES
from riskplatform.session import get_spark

LAST_DAY = "2022-09-10"
COLUMNS = [
    "event_ts", "sender", "receiver", "payment_format", "payment_currency",
    "sent_count_1h", "sent_count_24h", "amount_vs_avg", "is_new_receiver",
    "is_cross_currency", "received_count_24h", "received_unique_senders_24h",
    "received_amount_vs_avg", "is_laundering",
]


def add_split(df: DataFrame) -> DataFrame:
    """Label each row train, val or test by time. Rows sharing a timestamp stay in one split."""
    df = df.where(F.col("event_date") <= LAST_DAY)
    seconds = F.col("event_ts").cast("long")
    train_end, val_end = df.select(seconds.alias("s")).approxQuantile("s", [0.6, 0.8], 0.0)
    split = (
        F.when(seconds <= train_end, "train")
        .when(seconds <= val_end, "val")
        .otherwise("test")
    )
    return df.withColumn("split", split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warehouse", default="warehouse")
    parser.add_argument("--out", default="data/model")
    args = parser.parse_args()

    spark = get_spark(args.warehouse)
    spark.sparkContext.setLogLevel("ERROR")
    data = add_split(spark.table(FEATURES)).select(
        *COLUMNS,
        F.col("amount_paid").cast("double").alias("amount_paid"),
        "split",
    ).cache()
    for name in ("train", "val", "test"):
        part = data.where(F.col("split") == name).drop("split")
        part.write.mode("overwrite").parquet(str(Path(args.out, f"{name}.parquet")))
    data.groupBy("split").agg(
        F.count("*").alias("rows"),
        F.sum("is_laundering").alias("laundering"),
        F.min("event_ts").alias("first"),
        F.max("event_ts").alias("last"),
    ).orderBy("first").show(truncate=False)
    spark.stop()
