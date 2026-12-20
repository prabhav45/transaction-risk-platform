import random
from datetime import datetime, timedelta

import pandas as pd

from riskplatform.features import add_features
from riskplatform.pandas_features import WINDOWS, add_count_features


def test_pandas_matches_spark(spark):
    rng = random.Random(7)
    accounts = [("1", "A"), ("1", "B"), ("2", "A"), ("3", "C"), ("3", "D")]
    rows = []
    for i in range(300):
        (from_bank, from_account), (to_bank, to_account) = rng.sample(accounts, 2)
        # Minutes only, with many repeats, to exercise the same-minute rule.
        ts = datetime(2022, 9, 3) + timedelta(minutes=rng.randrange(3 * 24 * 60))
        rows.append((i, from_bank, from_account, to_bank, to_account, ts))
    columns = ["id", "from_bank", "from_account", "to_bank", "to_account", "event_ts"]

    # Plain Python rows go to both libraries, so neither converts the other's data.
    pdf = pd.DataFrame(rows, columns=columns)
    sdf = spark.createDataFrame(rows, columns).selectExpr(
        "*", "cast(1 as decimal(20,6)) as amount_paid",
        "cast(1 as decimal(20,6)) as amount_received",
        "'USD' as payment_currency", "'USD' as receiving_currency",
    )
    names = list(WINDOWS)
    spark_rows = add_features(sdf).select("id", *names).collect()
    from_spark = pd.DataFrame([r.asDict() for r in spark_rows])
    from_pandas = add_count_features(pdf)[["id", *names]]

    expected = from_spark.sort_values("id").reset_index(drop=True)
    actual = from_pandas.sort_values("id").reset_index(drop=True)
    assert expected[names].sum().min() > 0          # the windows are not all empty
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
