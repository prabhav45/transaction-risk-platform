"""Parse and validate raw transactions. No I/O here, so it is easy to test."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Order matches the IBM AML CSV. Its header repeats "Account", so we name
# the columns ourselves. Everything is read as a string, then cast below, so
# a malformed value becomes a rejected row rather than a silent null.
RAW_COLUMNS = [
    "ts", "from_bank", "from_account", "to_bank", "to_account",
    "amount_received", "receiving_currency", "amount_paid",
    "payment_currency", "payment_format", "is_laundering",
]
RAW_SCHEMA = ", ".join(f"{c} string" for c in RAW_COLUMNS)


def parse(raw: DataFrame) -> DataFrame:
    """Cast types and add `reject_reason` (null when the row is valid)."""
    typed = (
        raw.withColumn("event_ts", F.to_timestamp("ts", "yyyy/MM/dd HH:mm"))
        .withColumn("event_date", F.to_date("event_ts"))
        .withColumn("amount_received", F.col("amount_received").cast("decimal(20,6)"))
        .withColumn("amount_paid", F.col("amount_paid").cast("decimal(20,6)"))
        .withColumn("is_laundering", F.col("is_laundering").cast("int"))
    )
    reason = (
        F.when(F.col("event_ts").isNull(), "bad_timestamp")
        .when(F.col("from_account").isNull() | F.col("to_account").isNull(), "missing_account")
        .when(F.col("amount_paid").isNull() | (F.col("amount_paid") <= 0), "bad_amount_paid")
        .when(
            F.col("amount_received").isNull() | (F.col("amount_received") <= 0),
            "bad_amount_received",
        )
        .when(
            F.col("is_laundering").isNull() | ~F.col("is_laundering").isin(0, 1),
            "bad_label",
        )
    )
    return typed.withColumn("reject_reason", reason)


def split(parsed: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Return (valid, rejected)."""
    valid = parsed.where("reject_reason is null").drop("ts", "reject_reason")
    return valid, parsed.where("reject_reason is not null")
