import pytest

from riskplatform.quality import problems
from riskplatform.split_days import split_days


def test_split_days(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "Timestamp,Amount\n"
        "2022/09/01 00:20,1\n"
        "2022/09/02 10:00,2\n"
        "2022/09/01 23:59,3\n"
        "garbage,4\n"
    )
    counts = split_days(str(raw), str(tmp_path / "out"))
    assert counts == {"2022-09-01": 2, "2022-09-02": 1, "bad-date": 1}
    lines = (tmp_path / "out" / "2022-09-01.csv").read_text().splitlines()
    assert lines == ["Timestamp,Amount", "2022/09/01 00:20,1", "2022/09/01 23:59,3"]


@pytest.mark.parametrize(
    "counts, expected",
    [
        ((1000, 0, 5000, 5000), []),
        ((1000, 10, 5000, 5000), []),                          # exactly 1%: fine
        ((0, 0, 5000, 5000), ["no valid rows"]),
        ((1000, 50, 5000, 5000), ["rows rejected"]),
        ((1000, 0, 5000, 4999), ["features table has 4999 rows"]),
    ],
)
def test_quality_problems(counts, expected):
    found = problems(*counts)
    assert len(found) == len(expected)
    assert all(e in f for e, f in zip(expected, found))
