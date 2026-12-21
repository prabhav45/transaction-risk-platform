"""What is needed to score a payment with the trained XGBoost model.

Kept apart from models.py so the API image needs only XGBoost and pandas,
not the training libraries (scikit-learn, PyTorch).
"""

import numpy as np
import pandas as pd
import xgboost as xgb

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


Model = xgb.XGBClassifier | xgb.Booster


def booster(model: Model) -> xgb.Booster:
    """Training uses XGBClassifier, which needs scikit-learn; serving loads the
    plain Booster, which does not. Both work here."""
    return model.get_booster() if isinstance(model, xgb.XGBClassifier) else model


def best_trees(model: Model) -> tuple[int, int]:
    """Training stopped early but kept 50 trees past the best one. Use only
    trees up to the best, so serving matches what was evaluated."""
    b = booster(model)
    try:
        return (0, b.best_iteration + 1)
    except AttributeError:          # trained without early stopping
        return (0, 0)               # (0, 0) means all trees


def score_xgboost(model: Model, X: pd.DataFrame) -> np.ndarray:
    """Probability of laundering, from 0 to 1."""
    return booster(model).predict(xgb.DMatrix(X), iteration_range=best_trees(model))


def reasons(model: Model, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
    """For each row, the features that pushed its score up the most.

    Uses SHAP values: each prediction is split into one contribution per
    feature, and the contributions add up to the model's output.
    """
    contribs = booster(model).predict(
        xgb.DMatrix(X), pred_contribs=True, iteration_range=best_trees(model)
    )[:, :-1]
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
