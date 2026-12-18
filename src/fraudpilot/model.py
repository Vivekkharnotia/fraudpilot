"""Feature engineering, model definition and evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score

from .simulate import LABEL, TYPES

MODEL_FEATURES = [
    "type_code", "amount", "hour", "oldbalance_orig", "newbalance_orig", "oldbalance_dest",
    "newbalance_dest", "account_age_days", "txns_last_24h", "new_device",
    "balance_error_orig", "balance_error_dest", "amount_to_balance", "is_night",
]
TARGET_PRECISION = 0.90


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["type_code"] = df["type"].map({t: i for i, t in enumerate(TYPES)}).fillna(-1).astype(int)
    for c in ["amount", "hour", "oldbalance_orig", "newbalance_orig", "oldbalance_dest",
              "newbalance_dest", "account_age_days", "txns_last_24h", "new_device"]:
        x[c] = df[c].astype(float)
    x["balance_error_orig"] = df["oldbalance_orig"] - df["amount"] - df["newbalance_orig"]
    x["balance_error_dest"] = df["oldbalance_dest"] + df["amount"] - df["newbalance_dest"]
    x["amount_to_balance"] = df["amount"] / (df["oldbalance_orig"] + 1.0)
    x["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    return x[MODEL_FEATURES]


@dataclass
class FraudModel:
    clf: HistGradientBoostingClassifier
    threshold: float
    version: str = "dev"
    metrics: dict = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(build_features(df))[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "FraudModel":
        return joblib.load(path)


def fit(train: pd.DataFrame, valid: pd.DataFrame, params: dict, version: str = "dev") -> FraudModel:
    clf = HistGradientBoostingClassifier(
        learning_rate=params.get("learning_rate", 0.08),
        max_iter=params.get("max_iter", 300),
        max_leaf_nodes=params.get("max_leaf_nodes", 31),
        l2_regularization=params.get("l2_regularization", 1.0),
        min_samples_leaf=params.get("min_samples_leaf", 20),
        categorical_features=[0],
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=params.get("n_iter_no_change", 10),
        random_state=params.get("seed", 7),
    )
    clf.fit(build_features(train), train[LABEL])
    proba = clf.predict_proba(build_features(valid))[:, 1]
    threshold = pick_threshold(valid[LABEL].to_numpy(), proba, TARGET_PRECISION)
    return FraudModel(clf=clf, threshold=threshold, version=version)


def pick_threshold(y: np.ndarray, proba: np.ndarray, target_precision: float) -> float:
    """Lowest threshold whose precision reaches the target (maximises recall at that precision)."""
    prec, rec, thr = precision_recall_curve(y, proba)
    ok = np.flatnonzero(prec[:-1] >= target_precision)
    return float(thr[ok[0]]) if len(ok) else 0.5


def evaluate(model: FraudModel, df: pd.DataFrame) -> dict:
    y = df[LABEL].to_numpy()
    proba = model.predict_proba(df)
    pred = (proba >= model.threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y, proba)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "fraud_rate": round(float(y.mean()), 5),
        "n": int(len(y)),
    }
