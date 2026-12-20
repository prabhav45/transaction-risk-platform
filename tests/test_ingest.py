import pytest

from riskplatform.ingest import ingest
from riskplatform.make_sample import main as make_sample
from riskplatform.transform import RAW_SCHEMA, parse


GOOD = ("2022/09/01 00:20", "010", "A1", "020", "B1", "5.00", "US Dollar",
        "5.00", "US Dollar", "ACH", "0")


@pytest.mark.parametrize(
    "index, value, reason",
    [
        (0, GOOD[0], None),
        (0, "not a date", "bad_timestamp"),
        (2, None, "missing_account"),
        (7, "-5", "bad_amount_paid"),
        (5, "abc", "bad_amount_received"),
        (10, "7", "bad_label"),
    ],
)
def test_reject_reasons(spark, index, value, reason):
    row = list(GOOD)
    row[index] = value
    result = parse(spark.createDataFrame([tuple(row)], RAW_SCHEMA)).first()
    assert result.reject_reason == reason


def test_rerun_does_not_duplicate_rows(spark, tmp_path):
    first, second = str(tmp_path / "a.csv"), str(tmp_path / "b.csv")
    make_sample(first, rows=200, bad=5)
    make_sample(second, rows=100, bad=2)

    assert ingest(spark, first) == {"valid": 195, "rejected": 5}
    assert ingest(spark, second) == {"valid": 98, "rejected": 2}
    assert ingest(spark, first) == {"valid": 195, "rejected": 5}
    assert spark.table("risk.bronze.transactions").count() == 293
