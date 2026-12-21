"""HTTP API that scores one payment with the trained XGBoost model.

Run: uvicorn riskplatform.api:main --factory --port 8000
Then open http://localhost:8000/docs to try it.

The caller sends the payment's features, as the pipeline computes them.
The API returns a score from 0 to 1, whether it passes the alert
threshold, and the features that pushed the score up the most.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, Field

from riskplatform import scoring as m


class Payment(BaseModel):
    transaction_id: str | None = None
    payment_format: str = Field(examples=["ACH"])
    payment_currency: str = Field(examples=["US Dollar"])
    amount_paid: float = Field(gt=0, examples=[12500.0])
    sent_count_1h: int = Field(ge=0)
    sent_count_24h: int = Field(ge=0)
    amount_vs_avg: float | None = Field(None, description="Null: no sender history in this currency")
    is_new_receiver: Literal[0, 1]
    is_cross_currency: Literal[0, 1]
    received_count_24h: int = Field(ge=0)
    received_unique_senders_24h: int = Field(ge=0)
    received_amount_vs_avg: float | None = Field(None, description="Null: no receiver history")


class Score(BaseModel):
    transaction_id: str | None
    score: float
    flagged: bool
    reasons: list[str]
    model_version: str


class Scorer:
    """The model plus what it needs to turn a payment into its input columns."""

    def __init__(self, model_dir: str, threshold: float):
        folder = Path(model_dir)
        model_file = folder / "xgboost.json"
        self.model = xgb.Booster(model_file=str(model_file))
        meta = json.loads((folder / "xgboost_columns.json").read_text())
        self.columns, self.categories = meta["columns"], meta["categories"]
        self.version = hashlib.sha256(model_file.read_bytes()).hexdigest()[:12]
        self.threshold = threshold

    def score(self, payment: Payment) -> Score:
        X = m.make_matrix(pd.DataFrame([payment.model_dump()]), self.categories)
        X = X[self.columns]          # same column order as in training
        score = float(m.score_xgboost(self.model, X)[0])
        return Score(
            transaction_id=payment.transaction_id,
            score=score,
            flagged=score >= self.threshold,
            reasons=m.reasons(self.model, X)[0],
            model_version=self.version,
        )


def create_app(model_dir: str, threshold: float) -> FastAPI:
    scorer = Scorer(model_dir, threshold)
    app = FastAPI(title="Transaction risk scoring")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": scorer.version, "alert_threshold": scorer.threshold}

    @app.post("/score")
    def score(payment: Payment) -> Score:
        return scorer.score(payment)

    return app


def default_threshold(model_dir: str) -> float:
    """ALERT_THRESHOLD if set, else the one picked by `riskplatform.threshold`."""
    if "ALERT_THRESHOLD" in os.environ:
        return float(os.environ["ALERT_THRESHOLD"])
    return json.loads((Path(model_dir) / "threshold.json").read_text())["threshold"]


def main() -> FastAPI:
    """Build the app from environment variables, so Docker and Kubernetes can set them."""
    model_dir = os.environ.get("MODEL_DIR", "models")
    return create_app(model_dir, default_threshold(model_dir))
