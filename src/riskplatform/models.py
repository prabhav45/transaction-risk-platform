"""Models that score how suspicious each payment is, plus how we judge them.

Each model is fit on the training split, tuned on validation, and judged on
test with PR-AUC (average precision). Accuracy is useless here: about 1 in
1,000 payments is laundering, so "never laundering" is 99.9% accurate.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

LABEL = "is_laundering"
NUMERIC = [
    "sent_count_1h", "sent_count_24h", "amount_vs_avg", "is_new_receiver",
    "is_cross_currency", "received_count_24h", "received_unique_senders_24h",
    "received_amount_vs_avg",
]
CATEGORICAL = ["payment_format", "payment_currency"]


def categories(train: pd.DataFrame) -> dict[str, list[str]]:
    """The category values seen in training, so every split gets the same columns."""
    return {c: sorted(train[c].unique()) for c in CATEGORICAL}


def make_matrix(df: pd.DataFrame, cats: dict[str, list[str]]) -> pd.DataFrame:
    """Numbers only. Nulls stay NaN, meaning "no history"; XGBoost handles them."""
    X = df[NUMERIC].astype("float64")
    # Amounts are in many currencies, so the currency columns give them meaning.
    X["log_amount"] = np.log1p(df["amount_paid"].astype("float64"))
    for column, values in cats.items():
        for value in values:          # a value unseen in training gets all zeros
            X[f"{column}={value}"] = (df[column] == value).astype("float64")
    return X


def pr_auc(y, scores) -> float:
    return float(average_precision_score(y, scores))


def precision_at(y, scores, k: int) -> float:
    """Of the k highest-scored payments, the share that really are laundering."""
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


# --- 1. Baseline: one rule anyone could write --------------------------------

def fit_baseline(train: pd.DataFrame) -> pd.Series:
    """Laundering rate of each payment format in training (ACH is the riskiest)."""
    return train.groupby("payment_format")[LABEL].mean()


def score_baseline(rates: pd.Series, df: pd.DataFrame) -> np.ndarray:
    return df["payment_format"].map(rates).fillna(0).to_numpy()


# --- 2. Isolation Forest: unusual payments, without looking at labels ---------

def fit_isolation_forest(X: pd.DataFrame, seed: int = 0) -> IsolationForest:
    # Each tree splits on random features until a payment is alone. Odd
    # payments get isolated in fewer splits. Labels are never used.
    model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
    return model.fit(X.fillna(1.0))   # 1.0 = "same as average", for no history


def score_isolation_forest(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    return -model.score_samples(X.fillna(1.0))   # higher = more unusual


# --- 3. XGBoost: learns from the labels --------------------------------------

def fit_xgboost(X_train, y_train, X_val, y_val, seed: int = 0) -> xgb.XGBClassifier:
    # Adds small decision trees one at a time, each fixing the last ones'
    # mistakes. Stops when validation PR-AUC has not improved for 50 trees.
    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.1, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="aucpr", early_stopping_rounds=50,
        random_state=seed, n_jobs=-1,
    )
    return model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)


def score_xgboost(model: xgb.XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def reasons(model: xgb.XGBClassifier, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
    """For each row, the features that pushed its score up the most.

    Uses SHAP values: each prediction is split into one contribution per
    feature, and the contributions add up to the model's output.
    """
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    out = []
    for row, values in zip(contribs, X.itertuples(index=False)):
        best = [i for i in np.argsort(-row)[:top] if row[i] > 0]
        out.append([f"{describe(X.columns[i], values[i])} (+{row[i]:.2f})" for i in best])
    return out


def describe(column: str, value: float) -> str:
    if "=" in column:                       # one-hot column, e.g. payment_format=ACH
        return column if value == 1 else f"not {column}"
    if np.isnan(value):
        return f"{column} missing (no history)"
    return f"{column}={value:.4g}"


# --- 5. Ensemble: kept only if it beats XGBoost alone ------------------------

def rank(scores) -> np.ndarray:
    """Scores on different scales become 0..1 by rank, so they can be averaged."""
    return pd.Series(scores).rank(pct=True).to_numpy()


def best_blend(y_val, val_scores: dict[str, np.ndarray], steps: int = 5):
    """Try weightings of the models' ranks on validation; return the best.

    Returns (weights, validation PR-AUC). Choosing on validation keeps the
    test split untouched until the final, one-time evaluation.
    """
    names = list(val_scores)
    ranks = {n: rank(s) for n, s in val_scores.items()}
    grid = np.linspace(0, 1, steps)
    best = (None, -1.0)
    for weights in np.array(np.meshgrid(*[grid] * len(names))).T.reshape(-1, len(names)):
        if weights.sum() == 0:
            continue
        blended = sum(w * ranks[n] for w, n in zip(weights, names))
        score = pr_auc(y_val, blended)
        if score > best[1]:
            best = ({n: float(w) for n, w in zip(names, weights / weights.sum())}, score)
    return best


def blend(weights: dict[str, float], scores: dict[str, np.ndarray]) -> np.ndarray:
    return sum(w * rank(scores[n]) for n, w in weights.items())
