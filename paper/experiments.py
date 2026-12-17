"""Experiments reported in the FraudPilot paper. Run from the repo root:

    python paper/experiments.py            # writes paper/results/*.json

All numbers are produced from the simulator and models in this repository with fixed seeds,
so every run gives the same results. The LLM-agent evaluation is run separately by the
"Agent evaluation" GitHub workflow (eval/run_eval.py) and saved to eval/results.json.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fraudpilot.explain import Explainer
from fraudpilot.incidents import faulty_release
from fraudpilot.model import build_features, evaluate, fit
from fraudpilot.monitor import run_check
from fraudpilot.simulate import FEATURES, LABEL, generate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "results"
WINDOW = 8000                      # payments per monitoring window (same as the agent evaluation)
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())


def baseline_model():
    """The model trained on pre-incident data only (same as eval/build_cases.py)."""
    m = fit(pd.read_parquet(ROOT / "data/train.parquet"), pd.read_parquet(ROOT / "data/valid.parquet"),
            PARAMS["model"], version="v-baseline")
    m.metrics = {"holdout": evaluate(m, pd.read_parquet(ROOT / "data/holdout.parquet"))}
    return m


def check(model, ref, cur, ref_metrics, ref_version):
    with tempfile.TemporaryDirectory() as d:
        s = run_check(model, ref, cur[FEATURES + [LABEL]], ref_metrics, Path(d), html=False,
                      reference_version=ref_version)
        perf = json.loads((Path(d) / "performance.json").read_text())
        drift = json.loads((Path(d) / "drift.json").read_text())
    return {"alert": s["alert"], "any_feature_drift": len(s["drifted_features"]) > 0,
            "dataset_drift": bool(drift["dataset_drift"]),
            "n_drifted": len(s["drifted_features"]), "dq": bool(s["data_quality_issues"]),
            "recall_drop_sig": bool(perf["recall_drop_significant"]),
            "precision_drop_sig": bool(perf["precision_drop_significant"]),
            "recall": perf["current"]["recall"], "precision": perf["current"]["precision"]}


def exp_detection(model, ref):
    """Alert rate and which signals fire, per incident type and severity."""
    rm = model.metrics["holdout"]
    bad = faulty_release(model)
    rows = []
    for sev in [0.2, 0.4, 0.6, 0.8, 1.0]:
        for sc in ["smurfing", "merchant_fraud", "balance_bug", "festival_sale"]:
            for seed in range(1, 11):
                r = check(model, ref, generate(WINDOW, 5000 + seed, sc, severity=sev), rm, model.version)
                rows.append({"scenario": sc, "severity": sev, "seed": seed, **r})
        print(f"detection severity {sev} done", flush=True)
    for seed in range(1, 31):
        r = check(model, ref, generate(WINDOW, 6000 + seed, "baseline"), rm, model.version)
        rows.append({"scenario": "baseline", "severity": 1.0, "seed": seed, **r})
    for seed in range(1, 11):
        r = check(bad, ref, generate(WINDOW, 7000 + seed, "bad_model"), rm, model.version)
        rows.append({"scenario": "bad_model", "severity": 1.0, "seed": seed, **r})
    return rows


def exp_healing(model, ref):
    """Twelve monitoring windows: normal traffic, then a cash-out fraud shift from window 5.
    With self-healing, the alert in window 5 is approved, a labelled batch from the new traffic
    is used to retrain, and the new model serves from window 7 (after the promotion gate)."""
    fb = generate(40000, 41477, "smurfing")           # the approved labelled batch (feedback.yaml)
    cut = int(len(fb) * 0.75)
    train = pd.concat([pd.read_parquet(ROOT / "data/train.parquet"), fb.iloc[:cut]], ignore_index=True)
    valid = pd.concat([pd.read_parquet(ROOT / "data/valid.parquet"), fb.iloc[cut:]], ignore_index=True)
    t0 = time.perf_counter()
    new = fit(train, valid, PARAMS["model"], version="v-retrained")
    retrain_s = time.perf_counter() - t0
    holdout = pd.read_parquet(ROOT / "data/holdout.parquet")
    recent = generate(20000, 8888, "smurfing")
    gate = {}
    for name, m in [("before", model), ("after", new)]:
        gate[name] = {"holdout": evaluate(m, holdout), "new_pattern": evaluate(m, recent)}
    rm = model.metrics["holdout"]
    windows = []
    for w in range(1, 13):
        sc = "baseline" if w <= 4 else "smurfing"
        cur = generate(WINDOW, 9000 + w, sc)
        static = check(model, ref, cur, rm, model.version)
        healed_model = new if w >= 7 else model
        healed = static if w < 7 else check(new, ref, cur, rm, model.version)
        windows.append({"window": w, "scenario": sc, "static": static, "healed": healed,
                        "serving": healed_model.version})
    return {"gate": gate, "retrain_seconds": round(retrain_s, 1), "windows": windows,
            "thresholds": {"before": model.threshold, "after": new.threshold}}


def exp_rollback(model):
    """The simulated faulty hotfix versus the last good model, on normal traffic."""
    bad = faulty_release(model)
    rows = []
    for seed in range(1, 11):
        cur = generate(20000, 7500 + seed, "baseline")
        rows.append({"seed": seed, "good": evaluate(model, cur), "faulty": evaluate(bad, cur)})
    return rows


def exp_explanations(model):
    """Speed and exactness of the tree-path reason codes, and their agreement with SHAP."""
    import shap

    df = pd.concat([generate(6000, 9500 + i, sc) for i, sc in
                    enumerate(["baseline", "smurfing", "merchant_fraud", "festival_sale", "balance_bug"])],
                   ignore_index=True)
    p = model.predict_proba(df)
    flagged = df[p >= model.threshold].reset_index(drop=True)
    X = build_features(flagged)
    ex = Explainer(model)
    t = time.perf_counter(); c = ex.contributions(flagged); t_path = time.perf_counter() - t
    roots = sum(tr.nodes["value"][0] for tr in ex.trees)
    raw = model.clf.decision_function(X)
    add_err = float(np.abs(ex.baseline + roots + c.sum(axis=1).to_numpy() - raw).max())
    se = shap.TreeExplainer(model.clf)
    t = time.perf_counter(); sv = se.shap_values(X); t_shap = time.perf_counter() - t
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., 1]
    cols = list(X.columns)
    ours = c[cols].to_numpy()
    top1 = ours.argmax(1); s_rank = np.argsort(-sv, 1)
    return {"flagged": int(len(flagged)),
            "seconds_tree_path": round(t_path, 4), "seconds_shap": round(t_shap, 4),
            "ms_per_1000_tree_path": round(1000 * t_path / len(flagged) * 1000, 2),
            "ms_per_1000_shap": round(1000 * t_shap / len(flagged) * 1000, 2),
            "max_additivity_error": add_err,
            "top1_equal": round(float((top1 == s_rank[:, 0]).mean()), 3),
            "top1_in_shap_top3": round(float(np.mean([top1[i] in s_rank[i, :3] for i in range(len(top1))])), 3),
            "top3_overlap": round(float(np.mean([len(set(np.argsort(-ours[i])[:3]) & set(s_rank[i, :3])) / 3
                                                  for i in range(len(top1))])), 3)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = baseline_model()
    ref = pd.read_parquet(ROOT / "data/reference.parquet")
    (OUT / "baseline_model.json").write_text(json.dumps({"holdout": model.metrics["holdout"],
                                                         "threshold": model.threshold}, indent=2))
    (OUT / "explanations.json").write_text(json.dumps(exp_explanations(model), indent=2)); print("explanations done", flush=True)
    (OUT / "rollback.json").write_text(json.dumps(exp_rollback(model), indent=2)); print("rollback done", flush=True)
    (OUT / "healing.json").write_text(json.dumps(exp_healing(model, ref), indent=2, default=float)); print("healing done", flush=True)
    (OUT / "detection.json").write_text(json.dumps(exp_detection(model, ref), indent=2)); print("detection done", flush=True)


if __name__ == "__main__":
    main()
