"""Train every model, compare them on validation and test, and save the results.

Usage: python -m riskplatform.dataset   (once, to make the split files)
       python -m riskplatform.train

The test split is only used for the final numbers, never to make choices.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from riskplatform import models as m
from riskplatform.embeddings import embedding_features, train_embeddings


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main(data_dir: str) -> None:
    data = Path(data_dir)
    split = {name: pd.read_parquet(data / f"{name}.parquet") for name in ("train", "val", "test")}
    y = {name: df[m.LABEL].to_numpy() for name, df in split.items()}
    cats = m.categories(split["train"])
    X = {name: m.make_matrix(df, cats) for name, df in split.items()}
    scores: dict[str, dict] = {}

    log("baseline")
    rates = m.fit_baseline(split["train"])
    scores["baseline"] = {n: m.score_baseline(rates, split[n]) for n in ("val", "test")}

    log("isolation forest")
    forest = m.fit_isolation_forest(X["train"])
    scores["isolation_forest"] = {n: m.score_isolation_forest(forest, X[n]) for n in ("val", "test")}

    log("xgboost")
    booster = m.fit_xgboost(X["train"], y["train"], X["val"], y["val"])
    scores["xgboost"] = {n: m.score_xgboost(booster, X[n]) for n in ("val", "test")}

    log("account embeddings")
    vectors = train_embeddings(split["train"]["sender"], split["train"]["receiver"])
    XE = {n: X[n].join(embedding_features(split[n], vectors)) for n in X}
    log("xgboost + embeddings")
    booster_emb = m.fit_xgboost(XE["train"], y["train"], XE["val"], y["val"])
    scores["xgboost_embeddings"] = {n: m.score_xgboost(booster_emb, XE[n]) for n in ("val", "test")}

    log("ensemble")
    members = ["xgboost", "xgboost_embeddings", "isolation_forest"]
    weights, ensemble_val = m.best_blend(y["val"], {n: scores[n]["val"] for n in members})
    scores["ensemble"] = {
        n: m.blend(weights, {k: scores[k][n] for k in members}) for n in ("val", "test")
    }
    xgboost_val = m.pr_auc(y["val"], scores["xgboost"]["val"])
    keep_ensemble = ensemble_val > xgboost_val

    results = {
        "test_rows": int(len(y["test"])),
        "test_laundering": int(y["test"].sum()),
        "random_pr_auc": float(y["test"].mean()),
        "ensemble_weights": weights,
        "ensemble_kept": bool(keep_ensemble),
        "models": {
            name: {
                "val_pr_auc": m.pr_auc(y["val"], s["val"]),
                "test_pr_auc": m.pr_auc(y["test"], s["test"]),
                "test_precision_at_1000": m.precision_at(y["test"], s["test"], 1000),
            }
            for name, s in scores.items()
        },
    }
    (data / "results.json").write_text(json.dumps(results, indent=2))
    booster.save_model(data / "xgboost.json")
    (data / "xgboost_columns.json").write_text(
        json.dumps({"columns": list(X["train"].columns), "categories": cats}, indent=2)
    )

    print(f"\nTest: {results['test_rows']:,} payments, {results['test_laundering']:,} laundering. "
          f"Random guessing PR-AUC = {results['random_pr_auc']:.4f}\n")
    print("| model | val PR-AUC | test PR-AUC | test precision in top 1,000 |")
    print("|---|---:|---:|---:|")
    for name, r in results["models"].items():
        print(f"| {name} | {r['val_pr_auc']:.3f} | {r['test_pr_auc']:.3f} "
              f"| {r['test_precision_at_1000']:.3f} |")
    print(f"\nEnsemble weights {weights}; kept: {keep_ensemble} "
          f"(val {ensemble_val:.3f} vs. XGBoost {xgboost_val:.3f})")

    print("\nTop 5 test payments by XGBoost, with reasons:")
    top = pd.Series(scores["xgboost"]["test"]).nlargest(5).index
    for i, why in zip(top, m.reasons(booster, X["test"].iloc[top])):
        row = split["test"].iloc[i]
        print(f"  score {scores['xgboost']['test'][i]:.3f}, laundering={row[m.LABEL]}, "
              f"{row['payment_format']}: {'; '.join(why)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/model")
    main(parser.parse_args().data)
