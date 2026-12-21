"""Pick the alert threshold from how many alerts analysts can review per day.

Usage: python -m riskplatform.threshold --per-day 500

Finds the score that would have produced that many alerts per day on the
validation split, saves it to models/threshold.json (the API's default),
and reports what that threshold does on the test split.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from riskplatform import scoring as s


def threshold_for(scores: np.ndarray, days: float, per_day: int) -> float:
    """The score of the k-th highest payment, where k = per_day * days."""
    k = max(1, min(len(scores), round(per_day * days)))
    return float(np.sort(scores)[::-1][k - 1])


def load(split: str, data: Path, model: xgb.Booster, cats) -> tuple[np.ndarray, np.ndarray, float]:
    df = pd.read_parquet(data / f"{split}.parquet")
    days = (df.event_ts.max() - df.event_ts.min()).total_seconds() / 86400
    return s.score_xgboost(model, s.make_matrix(df, cats)), df[s.LABEL].to_numpy(), days


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-day", type=int, default=500)
    parser.add_argument("--models", default="models")
    parser.add_argument("--data", default="data/model")
    args = parser.parse_args()

    folder = Path(args.models)
    model = xgb.Booster(model_file=str(folder / "xgboost.json"))
    cats = json.loads((folder / "xgboost_columns.json").read_text())["categories"]
    val_scores, _, val_days = load("val", Path(args.data), model, cats)
    cut = threshold_for(val_scores, val_days, args.per_day)

    test_scores, test_y, test_days = load("test", Path(args.data), model, cats)
    flagged = test_scores >= cut
    result = {
        "alerts_per_day": args.per_day,
        "threshold": cut,
        "test_alerts_per_day": round(float(flagged.sum() / test_days), 1),
        "test_precision": round(float(test_y[flagged].mean()), 3),
        "test_recall": round(float(test_y[flagged].sum() / test_y.sum()), 3),
    }
    (folder / "threshold.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
