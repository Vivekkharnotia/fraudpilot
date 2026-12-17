"""Reason codes: why the model flagged a payment.

Tree path attribution (the Saabas method): each payment is walked down every tree of the gradient
boosting model, and every split it passes credits the split's feature with the change in the node
value (in log-odds). The credits add up exactly to the model's raw score, and the largest pushes
towards "fraud" become short plain-English reasons, the way a bank explains a declined payment.

It needs no extra libraries, which keeps the live service inside 512 MB. How closely it matches
SHAP (TreeExplainer) is measured offline by `eval/explain_agreement.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import FraudModel, build_features


def _money(x: float) -> str:
    return f"₹{x:,.0f}"


def _reason(feature: str, row: pd.Series, feats: pd.Series) -> str | None:
    """Plain-English text for a feature that pushed the score towards fraud."""
    if feature == "amount_to_balance":
        if row["oldbalance_orig"] <= 0:
            return "Sender's balance is recorded as ₹0, so the amount exceeds it"
        ratio = feats["amount_to_balance"]
        return "Moves more than the sender's balance" if ratio > 1 else f"Moves {ratio:.0%} of the sender's balance"
    if feature in ("is_night", "hour"):
        return f"Made at {int(row['hour']):02d}:00, a high-risk hour" if feats["is_night"] else None
    if feature == "new_device":
        return "Sent from a device never seen on this account" if row["new_device"] else None
    if feature == "account_age_days":
        return f"Account is only {int(row['account_age_days'])} days old"
    if feature == "balance_error_dest":
        return "Receiver's balance did not go up by the amount sent"
    if feature == "balance_error_orig":
        return "Sender's balances do not add up"
    if feature == "txns_last_24h":
        return f"{int(row['txns_last_24h'])} payments from this account in the last 24 hours"
    if feature == "type_code":
        return f"{row['type'].replace('_', ' ').title()} payments carry more fraud risk"
    if feature == "amount":
        return f"Unusual amount of {_money(row['amount'])}"
    if feature == "newbalance_orig":
        return f"Leaves only {_money(row['newbalance_orig'])} in the sender's account"
    if feature == "oldbalance_orig":
        return f"Sender's starting balance of {_money(row['oldbalance_orig'])} fits the fraud pattern"
    if feature in ("oldbalance_dest", "newbalance_dest"):
        return "Receiver's account looks like a fresh or pass-through account"
    return None


class Explainer:
    def __init__(self, model: FraudModel, reference: pd.DataFrame | None = None):
        self.model = model
        clf = model.clf
        self.trees = [p[0] for p in clf._predictors]   # binary classification: one tree per iteration
        self.baseline = float(np.ravel(clf._baseline_prediction)[0])

    def _bitset_left(self, tree, bitset_idx: np.ndarray, cats: np.ndarray) -> np.ndarray:
        bits = tree.raw_left_cat_bitsets[bitset_idx]          # shape (n, 8) of uint32
        c = cats.astype(np.int64)
        ok = (c >= 0) & (c < 256)
        word = np.take_along_axis(bits, np.clip(c // 32, 0, 7)[:, None], axis=1)[:, 0]
        return ok & (((word >> (np.clip(c, 0, 255) % 32).astype(np.uint32)) & 1) == 1)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = build_features(df)
        X = feats.to_numpy(dtype=float)
        n, k = X.shape
        contrib = np.zeros((n, k))
        rows = np.arange(n)
        for tree in self.trees:
            nodes = tree.nodes
            idx = np.zeros(n, dtype=np.int64)
            active = ~nodes["is_leaf"][idx].astype(bool)
            while active.any():
                cur = idx[active]
                f = nodes["feature_idx"][cur]
                x = X[rows[active], f]
                go_left = np.where(np.isnan(x), nodes["missing_go_to_left"][cur].astype(bool),
                                   x <= nodes["num_threshold"][cur])
                cat = nodes["is_categorical"][cur].astype(bool)
                if cat.any():
                    go_left[cat] = self._bitset_left(tree, nodes["bitset_idx"][cur][cat], x[cat])
                nxt = np.where(go_left, nodes["left"][cur], nodes["right"][cur])
                np.add.at(contrib, (rows[active], f), nodes["value"][nxt] - nodes["value"][cur])
                idx[active] = nxt
                active = ~nodes["is_leaf"][idx].astype(bool)
        return pd.DataFrame(contrib, columns=feats.columns, index=df.index)

    def reasons(self, df: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """For each payment, up to `top` reasons that pushed it towards fraud, strongest first."""
        feats = build_features(df)
        contrib = self.contributions(df)
        out = []
        for i in df.index:
            row, f = df.loc[i], feats.loc[i]
            items, seen = [], set()
            for feature, value in contrib.loc[i].sort_values(ascending=False).items():
                if value <= 0.05 or len(items) >= top:
                    break
                text = _reason(feature, row, f)
                if text and text not in seen:
                    seen.add(text)
                    items.append({"feature": feature, "text": text, "impact": round(float(value), 2)})
            out.append(items)
        return out


def summarise(reasons: list[list[dict]]) -> list[dict]:
    """How often each kind of reason appears across a batch of flagged payments."""
    from collections import Counter

    labels = {"amount_to_balance": "Moves most of the balance", "is_night": "High-risk hour", "hour": "High-risk hour",
              "new_device": "New device", "account_age_days": "Very new account",
              "balance_error_dest": "Receiver balance did not change", "balance_error_orig": "Sender balances do not add up",
              "txns_last_24h": "Many payments in 24 hours", "type_code": "Risky payment type", "amount": "Unusual amount",
              "newbalance_orig": "Account left nearly empty", "oldbalance_orig": "Sender balance pattern",
              "oldbalance_dest": "Fresh or pass-through receiver", "newbalance_dest": "Fresh or pass-through receiver"}
    c = Counter(labels.get(r["feature"], r["feature"]) for rs in reasons for r in rs)
    n = max(len(reasons), 1)
    return [{"reason": k, "count": v, "share": round(v / n, 3)} for k, v in c.most_common(6)]
