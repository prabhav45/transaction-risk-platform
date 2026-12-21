"""Local Spark session with an Iceberg catalog named `risk`."""

import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

ICEBERG_PACKAGE = "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.6.1"


def get_spark(warehouse: str = "warehouse") -> SparkSession:
    # Spark starts helper Python processes with whatever `python3` is first on
    # PATH. If that version differs from this one, jobs fail, so pin it here.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    return (
        SparkSession.builder.master("local[*]")
        .appName("riskplatform")
        # Everything runs on this machine, so always use its own address.
        # Otherwise Spark picks the network address, which breaks when it changes.
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.jars.packages", ICEBERG_PACKAGE)
        .config(
            "spark.sql.extensions",
            "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        )
        .config("spark.sql.catalog.risk", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.risk.type", "hadoop")
        .config("spark.sql.catalog.risk.warehouse", str(Path(warehouse).resolve()))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
