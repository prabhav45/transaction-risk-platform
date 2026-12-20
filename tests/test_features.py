import random
from datetime import datetime, timedelta

from riskplatform.features import add_features

COLUMNS = {
    "id": "int", "from_bank": "string", "from_account": "string",
    "to_bank": "string", "to_account": "string", "amount_paid": "decimal(20,6)",
    "payment_currency": "string", "receiving_currency": "string", "event_ts": "timestamp",
    "amount_received": "decimal(20,6)",
}


def features_by_id(spark, rows):
    # Load as text, then cast, so results do not depend on this machine's timezone.
    text = [tuple(str(value) for value in row) for row in rows]
    df = spark.createDataFrame(text, ", ".join(f"{c} string" for c in COLUMNS))
    df = df.selectExpr(*[f"cast({c} as {t}) as {c}" for c, t in COLUMNS.items()])
    return {r.id: r for r in add_features(df).collect()}


def tx(id, when, to="B", amount=100, bank="1", currency="USD", received="USD", to_bank="9"):
    ts = datetime(2022, 9, 3) + timedelta(minutes=when)
    return (id, bank, "A", to_bank, to, amount, currency, received, ts, amount)


def test_hand_checked_history(spark):
    rows = features_by_id(spark, [
        tx(1, 0, amount=100),
        tx(2, 30, amount=300),
        tx(3, 60, to="C", amount=400),
        tx(4, 60, to="C", amount=999),               # same minute as 3
        tx(5, 24 * 60 + 30, amount=50),              # exactly 24h after 2
        tx(6, 45, bank="2"),                         # same number, other bank
        tx(7, 50, currency="EUR", received="USD"),
    ])
    assert [rows[i].sent_count_1h for i in (1, 2, 3, 4, 6)] == [0, 1, 3, 3, 0]
    assert rows[5].sent_count_24h == 4               # 2, 7, 3 and 4, but not 1
    assert rows[1].amount_vs_avg is None
    assert rows[3].amount_vs_avg == 2.0              # 400 / avg(100, 300)
    assert rows[7].amount_vs_avg is None             # first EUR payment
    assert [rows[i].is_new_receiver for i in (1, 2, 3, 4, 5)] == [1, 0, 1, 1, 0]
    assert [rows[i].is_cross_currency for i in (1, 7)] == [0, 1]


def test_receiver_features(spark):
    rows = features_by_id(spark, [
        tx(1, 0, amount=100),                        # receiver 9_B, first payment
        tx(2, 30, amount=400, bank="2"),             # other sender, same receiver
        tx(3, 30, amount=100),                       # same minute as 2
        tx(4, 35, amount=600),                       # 1_A pays 9_B again
        tx(5, 24 * 60 + 30),                         # exactly 24h after 2 and 3
        tx(6, 10, to="C"),                           # other receiver
        tx(7, 40, to_bank="8"),                      # same number, other bank
        tx(8, 50, received="EUR"),                   # 9_B's first EUR payment
    ])
    count = {i: r.received_count_24h for i, r in rows.items()}
    unique = {i: r.received_unique_senders_24h for i, r in rows.items()}
    assert [count[i] for i in (1, 2, 3, 4, 5, 6, 7, 8)] == [0, 1, 1, 3, 4, 0, 0, 4]
    assert unique[4] == 2                            # 1, 2, 3 came from 1_A and 2_A
    assert unique[5] == 2                            # 2, 3, 4, 8, but not 1
    assert [unique[i] for i in (1, 2, 3, 6, 7)] == [0, 1, 1, 0, 0]
    assert rows[1].received_amount_vs_avg is None
    assert rows[2].received_amount_vs_avg == 4.0     # 400 / avg(100)
    assert rows[3].received_amount_vs_avg == 1.0     # 2 is in the same minute
    assert rows[4].received_amount_vs_avg == 3.0     # 600 / avg(100, 400, 100)
    assert rows[8].received_amount_vs_avg is None    # averages stay in one currency


def test_future_transactions_never_change_the_past(spark):
    rng = random.Random(1)
    rows = [
        tx(i, rng.randrange(5 * 24 * 60), to=rng.choice("BCDE"), amount=rng.randrange(1, 500))
        for i in range(200)
    ]
    cutoff = datetime(2022, 9, 5)
    everything = features_by_id(spark, rows)
    past_only = features_by_id(spark, [r for r in rows if r[8] < cutoff])
    assert 0 < len(past_only) < len(everything)
    assert all(everything[i] == row for i, row in past_only.items())
