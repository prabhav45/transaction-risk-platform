"""Local Spark session with an Iceberg catalog named `risk`."""

from pathlib import Path

from pyspark.sql import SparkSession

ICEBERG_PACKAGE = "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.6.1"


def get_spark(warehouse: str = "warehouse") -> SparkSession:
    return (
        SparkSession.builder.master("local[*]")
        .appName("riskplatform")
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
