"""Cut the big CSV into one file per day, as if a bank sent us a daily file.

Usage: python -m riskplatform.split_days data/raw/HI-Small_Trans.csv

The Airflow pipeline then loads one day per run, which makes retries and
backfills meaningful.
"""

import argparse
import csv
import re
from pathlib import Path

DAY = re.compile(r"^(\d{4})/(\d{2})/(\d{2})")


def split_days(path: str, out_dir: str = "data/landing") -> dict[str, int]:
    """Write <out_dir>/YYYY-MM-DD.csv for each day; return rows per file."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files, writers, counts = {}, {}, {}
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                match = DAY.match(row[0]) if row else None
                # Rows without a readable date still get loaded, and rejected.
                day = "-".join(match.groups()) if match else "bad-date"
                if day not in writers:
                    files[day] = open(out / f"{day}.csv", "w", newline="")
                    writers[day] = csv.writer(files[day])
                    writers[day].writerow(header)
                    counts[day] = 0
                writers[day].writerow(row)
                counts[day] += 1
    finally:
        for f in files.values():
            f.close()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--out", default="data/landing")
    args = parser.parse_args()
    for day, rows in sorted(split_days(args.path, args.out).items()):
        print(f"{day}: {rows:,} rows")
