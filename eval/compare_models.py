"""Compare FraudPilot's model with common alternatives on the same data.

Every model gets the same features and the same training and validation data, and its
threshold is picked by the same rule (the lowest threshold reaching the target precision
on validation). All are scored on one fresh holdout set none of them has seen.
Writes eval/model_comparison.json and prints a markdown table.

    pip install xgboost lightgbm   # optional; those rows are skipped if missing
    python eval/compare_models.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from fraudpilot.model import TARGET_PRECISION, build_features, pick_threshold
from fraudpilot.simulate import LABEL, generate

ROOT = Path(__file__).resolve().parents[1]
SEED = 7


def models() -> dict:
    num = [c for c in build_features(generate(10, 1)).columns if c != "type_code"]
    linear = ColumnTransformer([("type", OneHotEncoder(handle_unknown="ignore"), ["type_code"]),
                                ("num", StandardScaler(), num)])
    out = {
        "Logistic regression": make_pipeline(linear, LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        out["XGBoost"] = XGBClassifier(n_estimators=400, learning_rate=0.08, max_depth=6, subsample=0.9,
                                       colsample_bytree=0.9, n_jobs=-1, random_state=SEED, verbosity=0)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        out["LightGBM"] = LGBMClassifier(n_estimators=400, learning_rate=0.08, num_leaves=31, n_jobs=-1,
                                         random_state=SEED, verbose=-1)
    except ImportError:
        pass
    out["FraudPilot (HistGradientBoosting)"] = HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, categorical_features=[0],
        early_stopping=True, validation_fraction=0.1, random_state=SEED)
    return out


def main() -> None:
    train = pd.read_parquet(ROOT / "data/train.parquet")
    valid = pd.read_parquet(ROOT / "data/valid.parquet")
    test = generate(100_000, 9001, "baseline")
    Xtr, ytr = build_features(train), train[LABEL]
    Xva, yva = build_features(valid), valid[LABEL].to_numpy()
    Xte, yte = build_features(test), test[LABEL].to_numpy()

    rows = [{"model": "Always say 'not fraud'", "accuracy": round(1 - yte.mean(), 4), "precision": 0.0, "recall": 0.0,
             "f1": 0.0, "roc_auc": 0.5, "pr_auc": round(float(yte.mean()), 3), "train_seconds": 0.0}]
    for name, clf in models().items():
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        secs = time.perf_counter() - t0
        thr = pick_threshold(yva, clf.predict_proba(Xva)[:, 1], TARGET_PRECISION)
        p = clf.predict_proba(Xte)[:, 1]
        f = p >= thr
        rows.append({"model": name, "accuracy": round(accuracy_score(yte, f), 4),
                     "precision": round(precision_score(yte, f, zero_division=0), 3),
                     "recall": round(recall_score(yte, f), 3), "f1": round(f1_score(yte, f), 3),
                     "roc_auc": round(roc_auc_score(yte, p), 4), "pr_auc": round(average_precision_score(yte, p), 3),
                     "train_seconds": round(secs, 1)})
        print(f"done: {name}", flush=True)

    out = {"test_set": {"payments": len(test), "fraud": int(yte.sum())}, "target_precision": TARGET_PRECISION, "results": rows}
    (ROOT / "eval/model_comparison.json").write_text(json.dumps(out, indent=2))
    print("\n| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train time |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['accuracy']:.2%} | {r['precision']:.0%} | {r['recall']:.0%} | {r['f1']:.2f} | "
              f"{r['roc_auc']:.3f} | {r['pr_auc']:.3f} | {r['train_seconds']}s |")


if __name__ == "__main__":
    main()
