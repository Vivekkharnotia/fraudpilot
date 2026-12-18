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


def grids() -> dict:
    """Each model gets a comparable tuning budget; settings are chosen on the validation set only."""
    num = [c for c in build_features(generate(10, 1)).columns if c != "type_code"]
    linear = ColumnTransformer([("type", OneHotEncoder(handle_unknown="ignore"), ["type_code"]),
                                ("num", StandardScaler(), num)])
    g = {
        "Logistic regression": [make_pipeline(linear, LogisticRegression(C=C, max_iter=3000, class_weight=w))
                                for C in (0.1, 1.0, 10.0) for w in (None, "balanced")],
        "Decision tree": [DecisionTreeClassifier(max_depth=d, min_samples_leaf=m, random_state=SEED)
                          for d in (6, 8, 12, None) for m in (5, 20, 80)],
        "Random forest": [RandomForestClassifier(n_estimators=300, min_samples_leaf=m, max_features=f, n_jobs=-1,
                                                 random_state=SEED) for m in (1, 2, 5, 10) for f in ("sqrt", 0.5)],
    }
    try:
        from xgboost import XGBClassifier
        g["XGBoost"] = [XGBClassifier(n_estimators=3000, learning_rate=lr, max_depth=d, min_child_weight=mc,
                                      reg_lambda=l2, subsample=0.9, colsample_bytree=0.9, early_stopping_rounds=40,
                                      eval_metric="aucpr", n_jobs=-1, random_state=SEED, verbosity=0)
                        for lr in (0.03, 0.05) for d in (3, 4, 6) for l2 in (1.0, 10.0) for mc in (1, 5)]
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        g["LightGBM"] = [LGBMClassifier(n_estimators=3000, learning_rate=lr, num_leaves=nl, min_child_samples=m,
                                        reg_lambda=l2, n_jobs=-1, random_state=SEED, verbose=-1)
                         for lr in (0.03, 0.05) for nl in (7, 15, 31) for l2 in (1.0, 10.0) for m in (20, 80)]
    except ImportError:
        pass
    hgb = dict(categorical_features=[0], early_stopping=True, validation_fraction=0.1, random_state=SEED)
    g["Histogram gradient boosting, first release"] = [HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, **hgb)]
    g["Histogram gradient boosting, tuned (FraudPilot)"] = [HistGradientBoostingClassifier(
        learning_rate=lr, max_iter=3000, max_leaf_nodes=nl, l2_regularization=l2, min_samples_leaf=m,
        n_iter_no_change=40, **hgb) for lr in (0.03, 0.05) for nl in (7, 15, 31) for l2 in (1.0, 10.0) for m in (20, 80)]
    return g


def _fit(clf, Xtr, ytr, Xes, yes):
    name = type(clf).__name__
    if name == "XGBClassifier":
        clf.fit(Xtr, ytr, eval_set=[(Xes, yes)], verbose=False)
    elif name == "LGBMClassifier":
        import lightgbm
        clf.fit(Xtr, ytr, eval_set=[(Xes, yes)], eval_metric="average_precision",
                callbacks=[lightgbm.early_stopping(40, verbose=False)])
    else:
        clf.fit(Xtr, ytr)
    return clf


def main() -> None:
    train = pd.read_parquet(ROOT / "data/train.parquet")
    valid = pd.read_parquet(ROOT / "data/valid.parquet")
    test = generate(100_000, 9001, "baseline")
    Xtr, ytr = build_features(train), train[LABEL]
    Xva, yva = build_features(valid), valid[LABEL].to_numpy()
    Xte, yte = build_features(test), test[LABEL].to_numpy()

    rows = [{"model": "Always say 'not fraud'", "accuracy": round(1 - yte.mean(), 4), "precision": 0.0, "recall": 0.0,
             "f1": 0.0, "roc_auc": 0.5, "pr_auc": round(float(yte.mean()), 3), "train_seconds": 0.0}]
    # Early stopping for XGBoost/LightGBM uses a 10% slice of the training data, never the validation set.
    es = train.sample(frac=0.1, random_state=SEED).index
    fit_idx = train.index.difference(es)
    for name, cands in grids().items():
        best = None
        for clf in cands:
            t0 = time.perf_counter()
            _fit(clf, Xtr.loc[fit_idx], ytr.loc[fit_idx], Xtr.loc[es], ytr.loc[es]) if type(clf).__name__ in (
                "XGBClassifier", "LGBMClassifier") else _fit(clf, Xtr, ytr, None, None)
            secs = time.perf_counter() - t0
            score = average_precision_score(yva, clf.predict_proba(Xva)[:, 1])
            if best is None or score > best[0]:
                best = (score, clf, secs)
        _, clf, secs = best
        thr = pick_threshold(yva, clf.predict_proba(Xva)[:, 1], TARGET_PRECISION)
        p = clf.predict_proba(Xte)[:, 1]
        f = p >= thr
        rows.append({"model": name, "settings_tried": len(cands), "valid_pr_auc": round(best[0], 4), "accuracy": round(accuracy_score(yte, f), 4),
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
