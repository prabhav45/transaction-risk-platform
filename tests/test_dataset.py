from datetime import datetime, timedelta

from riskplatform.dataset import add_split


def test_split_by_time_and_drop_late_rows(spark):
    start = datetime(2022, 9, 1)
    rows = [(i, start + timedelta(hours=i)) for i in range(10)]
    rows.append((99, datetime(2022, 9, 11, 1)))      # after the last day
    df = spark.createDataFrame(rows, "id int, event_ts timestamp").selectExpr(
        "*", "to_date(event_ts) as event_date"
    )
    split = {r.id: r.split for r in add_split(df).collect()}
    assert 99 not in split
    assert [split[i] for i in range(10)] == ["train"] * 6 + ["val"] * 2 + ["test"] * 2
