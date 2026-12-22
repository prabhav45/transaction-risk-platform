"""Warn when new data stops looking like the data the model was trained on.

Usage:
    python -m riskplatform.drift reference              # once, after training
    python -m riskplatform.drift check 2022-09-09       # one day (or several)
    python -m riskplatform.drift check                  # every day in the table

Uses the Population Stability Index (PSI). Training values of each feature
are cut into 10 equal-sized buckets, plus one for "missing". For a new day,
PSI adds up how far each bucket's share moved:

    PSI = sum over buckets of (new% - train%) * ln(new% / train%)

Rule of thumb: under 0.1 stable, 0.1-0.25 worth watching, over 0.25 drift.
The model's scores are checked too: they can shift even when no single
feature does.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from riskplatform import scoring as s

REFERENCE = "drift_reference.json"
# Sept 1 is the simulator's warm-up day: every "Reinvestment" payment happens
# then, and almost every account is new. It does not look like a normal day,
# so the reference uses training days from Sept 2 on.
REFERENCE_START = "2022-09-02"
WATCH, DRIFT = 0.1, 0.25
NUMERIC = s.NUMERIC + ["log_amount", "score"]
CATEGORICAL = ["payment_format"]


def numeric_profile(values: pd.Series, bins: int = 10) -> dict:
    """Bucket edges from training quantiles, and each bucket's share."""
    present = values.dropna().to_numpy(dtype=float)
    # Counts are often 0, so many quantiles are equal; keep each edge once.
    edges = np.unique(np.quantile(present, np.linspace(0, 1, bins + 1)[1:-1]))
    return {"kind": "numeric", "edges": edges.tolist(),
            "expected": numeric_shares(values, edges).tolist()}


def numeric_shares(values: pd.Series, edges) -> np.ndarray:
    """Share of values in each bucket; the last bucket is "missing"."""
    present = values.dropna().to_numpy(dtype=float)
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    counts = np.append(counts, values.isna().sum())
    return counts / max(len(values), 1)


def categorical_profile(values: pd.Series) -> dict:
    return {"kind": "categorical", "expected": values.value_counts(normalize=True).to_dict()}


def categorical_shares(values: pd.Series, expected: dict) -> tuple[np.ndarray, np.ndarray]:
    """Shares for each training category, plus "other" for anything new."""
    share = values.value_counts(normalize=True)
    names = list(expected)
    actual = [share.get(n, 0.0) for n in names] + [1 - share.reindex(names).fillna(0).sum()]
    return np.array(list(expected.values()) + [0.0]), np.array(actual)


def psi(expected: np.ndarray, actual: np.ndarray, floor: float = 1e-4) -> float:
    # An empty bucket would mean ln(0); a tiny floor keeps PSI finite.
    e, a = np.clip(expected, floor, None), np.clip(actual, floor, None)
    return float(np.sum((a - e) * np.log(a / e)))


def level(value: float) -> str:
    return "drift" if value > DRIFT else "watch" if value > WATCH else "ok"


def with_scores(df: pd.DataFrame, model: xgb.Booster, cats: dict) -> pd.DataFrame:
    X = s.make_matrix(df, cats)
    return df.assign(log_amount=X["log_amount"], score=s.score_xgboost(model, X))


def build_reference(df: pd.DataFrame) -> dict:
    ref = {c: numeric_profile(df[c]) for c in NUMERIC}
    ref.update({c: categorical_profile(df[c]) for c in CATEGORICAL})
    return ref


def compare(df: pd.DataFrame, reference: dict) -> dict[str, float]:
    """PSI of each monitored column against the reference."""
    out = {}
    for column, ref in reference.items():
        if ref["kind"] == "numeric":
            out[column] = psi(np.array(ref["expected"]), numeric_shares(df[column], ref["edges"]))
        else:
            out[column] = psi(*categorical_shares(df[column], ref["expected"]))
    return out


def load_model(models: Path) -> tuple[xgb.Booster, dict]:
    model = xgb.Booster(model_file=str(models / "xgboost.json"))
    cats = json.loads((models / "xgboost_columns.json").read_text())["categories"]
    return model, cats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["reference", "check"])
    parser.add_argument("days", nargs="*", help="YYYY-MM-DD; default: every day in the table")
    parser.add_argument("--models", default="models")
    parser.add_argument("--data", default="data/model")
    parser.add_argument("--warehouse", default="warehouse")
    parser.add_argument("--out", default="data/drift")
    parser.add_argument("--fail", action="store_true", help="exit 1 if any column drifts")
    args = parser.parse_args()
    models = Path(args.models)
    model, cats = load_model(models)

    if args.command == "reference":
        train = pd.read_parquet(Path(args.data) / "train.parquet")
        train = with_scores(train[train.event_ts >= REFERENCE_START], model, cats)
        (models / REFERENCE).write_text(json.dumps(build_reference(train), indent=1) + "\n")
        print(f"Saved {models / REFERENCE} from {len(train):,} training rows since {REFERENCE_START}")
        sys.exit(0)

    from pyspark.sql import functions as F

    from riskplatform.features import FEATURES
    from riskplatform.session import get_spark

    reference = json.loads((models / REFERENCE).read_text())
    spark = get_spark(args.warehouse)
    spark.sparkContext.setLogLevel("ERROR")
    table = spark.table(FEATURES)
    days = args.days or [
        str(r.event_date) for r in table.select("event_date").distinct().orderBy("event_date").collect()
    ]
    columns = s.NUMERIC + s.CATEGORICAL + ["amount_paid"]
    drifted = False
    Path(args.out).mkdir(parents=True, exist_ok=True)
    print("| day | rows | worst column | PSI | level |")
    print("|---|---:|---|---:|---|")
    for day in days:
        df = table.where(F.col("event_date") == day).select(
            *[F.col(c).cast("double") if c in s.NUMERIC + ["amount_paid"] else F.col(c)
              for c in columns]
        ).toPandas()
        if df.empty:
            print(f"| {day} | 0 | no rows | | |")
            continue
        values = compare(with_scores(df, model, cats), reference)
        worst = max(values, key=values.get)
        report = {"day": day, "rows": len(df),
                  "psi": {c: round(v, 4) for c, v in values.items()},
                  "level": {c: level(v) for c, v in values.items()}}
        Path(args.out, f"{day}.json").write_text(json.dumps(report, indent=2) + "\n")
        drifted |= values[worst] > DRIFT
        print(f"| {day} | {len(df):,} | {worst} | {values[worst]:.3f} | {level(values[worst])} |",
              flush=True)
    spark.stop()
    sys.exit(1 if args.fail and drifted else 0)
