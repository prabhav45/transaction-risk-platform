import numpy as np
import pandas as pd

from riskplatform import models as m
from riskplatform.embeddings import embedding_features, train_embeddings


def frame(rows: int, seed: int = 0) -> pd.DataFrame:
    """Fake payments where ACH payments to busy receivers are the laundering ones."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 5, rows).astype(float) for c in m.NUMERIC})
    df["amount_paid"] = rng.uniform(1, 1000, rows)
    df["payment_format"] = rng.choice(["ACH", "Cheque", "Wire"], rows)
    df["payment_currency"] = rng.choice(["USD", "Euro"], rows)
    df[m.LABEL] = ((df.payment_format == "ACH") & (df.received_count_24h >= 4)).astype(int)
    return df


def test_matrix_columns_are_fixed_by_training_categories():
    train, other = frame(50), frame(50, seed=1)
    other.loc[0, "payment_format"] = "Bitcoin"       # never seen in training
    cats = m.categories(train)
    a, b = m.make_matrix(train, cats), m.make_matrix(other, cats)
    assert list(a.columns) == list(b.columns)
    assert b.filter(like="payment_format=").iloc[0].sum() == 0


def test_baseline_uses_training_rates():
    train = pd.DataFrame({"payment_format": ["ACH", "ACH", "Wire", "Wire"], m.LABEL: [1, 0, 0, 0]})
    rates = m.fit_baseline(train)
    test = pd.DataFrame({"payment_format": ["Wire", "ACH", "Cash"]})
    assert list(m.score_baseline(rates, test)) == [0.0, 0.5, 0.0]


def test_metrics():
    y = np.array([0, 1, 0, 1])
    assert m.pr_auc(y, [0.1, 0.9, 0.2, 0.8]) == 1.0
    assert m.precision_at(y, [0.1, 0.9, 0.95, 0.8], 2) == 0.5


def test_xgboost_learns_the_pattern_and_explains_it():
    train, val, test = frame(3000), frame(1000, seed=1), frame(1000, seed=2)
    cats = m.categories(train)
    X = {n: m.make_matrix(df, cats) for n, df in [("train", train), ("val", val), ("test", test)]}
    model = m.fit_xgboost(X["train"], train[m.LABEL], X["val"], val[m.LABEL])
    assert m.pr_auc(test[m.LABEL], m.score_xgboost(model, X["test"])) > 0.95
    top = test[m.LABEL].to_numpy().argmax()        # a real laundering row
    why = " ".join(m.reasons(model, X["test"].iloc[[top]])[0])
    assert "received_count_24h" in why and "payment_format=ACH (+" in why


def test_describe():
    assert m.describe("payment_format=ACH", 1.0) == "payment_format=ACH"
    assert m.describe("payment_format=ACH", 0.0) == "not payment_format=ACH"
    assert m.describe("amount_vs_avg", float("nan")) == "amount_vs_avg missing (no history)"
    assert m.describe("sent_count_1h", 3.0) == "sent_count_1h=3"


def test_blend_keeps_the_better_model():
    y = np.array([0, 0, 1, 1, 0, 1])
    good = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    noise = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3])
    weights, score = m.best_blend(y, {"good": good, "noise": noise})
    assert weights == {"good": 1.0, "noise": 0.0} and score == 1.0


def test_embeddings_give_nan_for_unseen_accounts():
    vectors = train_embeddings(pd.Series(["a", "b", "a"]), pd.Series(["b", "c", "c"]), dim=4, epochs=1)
    df = pd.DataFrame({"sender": ["a", "zzz"], "receiver": ["b", "c"]})
    features = embedding_features(df, vectors)
    assert features.shape == (2, 9)
    assert not features.iloc[0].isna().any()
    assert np.isnan(features.loc[1, "pair_score"]) and np.isnan(features.loc[1, "sender_emb_0"])


def test_saved_model_scores_like_the_trained_one(tmp_path):
    """The API loads a plain Booster; it must give the classifier's scores."""
    import xgboost as xgb

    train, val = frame(3000), frame(1000, seed=1)
    cats = m.categories(train)
    X_train, X_val = m.make_matrix(train, cats), m.make_matrix(val, cats)
    model = m.fit_xgboost(X_train, train[m.LABEL], X_val, val[m.LABEL])
    model.save_model(tmp_path / "model.json")
    loaded = xgb.Booster(model_file=str(tmp_path / "model.json"))
    assert loaded.num_boosted_rounds() > loaded.best_iteration + 1   # extra trees exist
    np.testing.assert_allclose(
        m.score_xgboost(loaded, X_val), model.predict_proba(X_val)[:, 1], rtol=1e-6
    )
