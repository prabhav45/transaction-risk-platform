"""Describe each transaction using only earlier behavior of its sender and receiver.

Usage: python -m riskplatform.features
"""

import argparse

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from riskplatform.ingest import TRANSACTIONS
from riskplatform.session import get_spark

FEATURES = "risk.silver.features"
HOUR = 60 * 60
DAY = 24 * HOUR


def add_features(tx: DataFrame) -> DataFrame:
    # Account numbers are only meaningful together with their bank.
    tx = (
        tx.withColumn("sender", F.concat_ws("_", "from_bank", "from_account"))
        .withColumn("receiver", F.concat_ws("_", "to_bank", "to_account"))
        .withColumn("ts_seconds", F.col("event_ts").cast("long"))
    )

    # Every window ends at -1 second. That excludes the current row, anything
    # later, and transactions in the same minute, whose order we cannot know.
    by_sender = Window.partitionBy("sender").orderBy("ts_seconds")
    past_hour = by_sender.rangeBetween(-HOUR, -1)
    past_day = by_sender.rangeBetween(-DAY, -1)
    # Same idea, but counting what the receiver got, from any sender.
    receiver_past_day = (
        Window.partitionBy("receiver").orderBy("ts_seconds").rangeBetween(-DAY, -1)
    )

    # Amounts are only comparable within one currency.
    past_same_currency = (
        Window.partitionBy("sender", "payment_currency")
        .orderBy("ts_seconds")
        .rangeBetween(Window.unboundedPreceding, -1)
    )
    receiver_past_same_currency = (
        Window.partitionBy("receiver", "receiving_currency")
        .orderBy("ts_seconds")
        .rangeBetween(Window.unboundedPreceding, -1)
    )
    past_same_pair = (
        Window.partitionBy("sender", "receiver")
        .orderBy("ts_seconds")
        .rangeBetween(Window.unboundedPreceding, -1)
    )

    amount = F.col("amount_paid").cast("double")
    received = F.col("amount_received").cast("double")
    return (
        tx.withColumn("sent_count_1h", F.count("*").over(past_hour))
        .withColumn("sent_count_24h", F.count("*").over(past_day))
        .withColumn("received_count_24h", F.count("*").over(receiver_past_day))
        # Many different senders paying one account is the "fan-in" pattern.
        .withColumn(
            "received_unique_senders_24h",
            F.size(F.collect_set("sender").over(receiver_past_day)),
        )
        # Null means the receiver has no history in this currency.
        .withColumn(
            "received_amount_vs_avg",
            received / F.avg(received).over(receiver_past_same_currency),
        )
        # Null means the sender has no history in this currency.
        .withColumn("amount_vs_avg", amount / F.avg(amount).over(past_same_currency))
        .withColumn("is_new_receiver", (F.count("*").over(past_same_pair) == 0).cast("int"))
        .withColumn(
            "is_cross_currency",
            (F.col("payment_currency") != F.col("receiving_currency")).cast("int"),
        )
        .drop("ts_seconds")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warehouse", default="warehouse")
    args = parser.parse_args()

    spark = get_spark(args.warehouse)
    spark.sparkContext.setLogLevel("WARN")
    spark.sql("CREATE NAMESPACE IF NOT EXISTS risk.silver")
    # Rebuilt in full, because one late transaction can change later rows.
    (
        add_features(spark.table(TRANSACTIONS))
        .writeTo(FEATURES)
        .using("iceberg")
        .partitionedBy(F.col("event_date"))
        .createOrReplace()
    )
    result = spark.table(FEATURES)
    print(f"{result.count()} rows in {FEATURES}")
    result.select(
        "sender", "event_ts", "sent_count_1h", "sent_count_24h",
        "amount_vs_avg", "is_new_receiver", "received_count_24h",
        "received_unique_senders_24h", "received_amount_vs_avg",
    ).show(10, truncate=False)
    spark.stop()
