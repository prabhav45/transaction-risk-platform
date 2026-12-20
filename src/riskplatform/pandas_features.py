"""The time-window count features from features.py, rewritten in pandas.

Only used to benchmark pandas against Spark. A test checks that both give
the same answers.
"""

import pandas as pd

# feature name -> (account column to group by, window length)
WINDOWS = {
    "sent_count_1h": ("sender", "1h"),
    "sent_count_24h": ("sender", "24h"),
    "received_count_24h": ("receiver", "24h"),
}


def add_count_features(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()
    tx["sender"] = tx["from_bank"] + "_" + tx["from_account"]
    tx["receiver"] = tx["to_bank"] + "_" + tx["to_account"]
    tx["one"] = 1
    for name, (account, length) in WINDOWS.items():
        # groupby returns accounts in sorted order, each with its rows in
        # time order. Sorting the table the same way lines the results up.
        tx = tx.sort_values([account, "event_ts"], kind="stable", ignore_index=True)
        # closed="left" covers [t - length, t): it leaves out the current
        # row and anything at the same timestamp, like Spark's -1 second.
        counts = (
            tx.groupby(account)
            .rolling(length, on="event_ts", closed="left")["one"]
            .sum()
        )
        tx[name] = counts.fillna(0).astype("int64").to_numpy()
    return tx.drop(columns="one")
