"""Write a small fake CSV in the IBM AML layout, including some bad rows.

Only for checking that the pipeline runs. Never report metrics from it.
Usage: python -m riskplatform.make_sample
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

HEADER = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account",
    "Amount Received", "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format", "Is Laundering",
]


def main(path: str = "data/raw/sample.csv", rows: int = 10_000, bad: int = 50) -> None:
    rng = random.Random(42)
    accounts = [(f"{rng.randrange(1, 100):03d}", f"8{i:08X}") for i in range(500)]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for i in range(rows):
            sender, receiver = rng.sample(accounts, 2)
            ts = datetime(2022, 9, 1) + timedelta(minutes=rng.randrange(10 * 24 * 60))
            amount = f"{rng.lognormvariate(6, 1.5) + 0.01:.2f}"
            paid = "-1.00" if i < bad else amount
            writer.writerow([
                ts.strftime("%Y/%m/%d %H:%M"), *sender, *receiver,
                amount, "US Dollar", paid, "US Dollar",
                rng.choice(["Cheque", "ACH", "Wire", "Credit Card"]),
                int(rng.random() < 0.001),
            ])
    print(f"Wrote {rows} rows to {out} ({bad} deliberately invalid)")


if __name__ == "__main__":
    main()
