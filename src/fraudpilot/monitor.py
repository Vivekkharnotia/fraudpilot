"""Drift, data-quality and performance monitoring.

The monitor compares a window of recent production traffic with the reference
data the model was trained on. It writes plain JSON evidence files that the
AI ops agent reads through its MCP tools, plus an Evidently HTML report for humans.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .model import FraudModel, build_features, evaluate
from .simulate import FEATURES, LABEL, NUMERIC, TYPES

BALANCE_COLS = ["oldbalance_orig", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]


def _evidently_drift(reference: pd.DataFrame, current: pd.DataFrame, html: Path | None) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snap = Report([DataDriftPreset()]).run(reference_data=reference[FEATURES], current_data=current[FEATURES])
    if html is not None:
        html.parent.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(html))
    out = {}
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if cfg.get("type", "").endswith("ValueDrift"):
            out[cfg["column"]] = {"method": cfg["method"], "score": float(m["value"]),
                                  "threshold": float(cfg["threshold"])}
    for col, r in out.items():
        # p-value methods drift when the value is below the threshold, distance methods when above.
        r["drifted"] = r["score"] < r["threshold"] if "p_value" in r["method"] else r["score"] > r["threshold"]
    return out


def drift_summary(reference: pd.DataFrame, current: pd.DataFrame, html: Path | None = None) -> dict:
    cols = _evidently_drift(reference, current, html)
    for c in NUMERIC:
        cols[c].update({
            "ref_median": round(float(reference[c].median()), 2),
            "cur_median": round(float(current[c].median()), 2),
            "change_pct": round(100 * (current[c].median() - reference[c].median()) / (abs(reference[c].median()) + 1e-9), 1),
        })
    ref_mix = reference["type"].value_counts(normalize=True).reindex(TYPES, fill_value=0)
    cur_mix = current["type"].value_counts(normalize=True).reindex(TYPES, fill_value=0)
    cols["type"].update({"ref_share": ref_mix.round(4).to_dict(), "cur_share": cur_mix.round(4).to_dict()})
    drifted = [c for c, r in cols.items() if r["drifted"]]
    return {
        "n_reference": len(reference),
        "n_current": len(current),
        "drifted_features": drifted,
        "share_drifted": round(len(drifted) / len(cols), 3),
        "dataset_drift": len(drifted) / len(cols) >= 0.3,
        "features": cols,
    }


def data_quality(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    def stats(df: pd.DataFrame) -> dict:
        f = build_features(df)
        out_types = df["type"].isin(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"])
        return {
            "missing_rate": round(float(df[FEATURES].isna().mean().mean()), 4),
            "zero_rate": {c: round(float((df[c] == 0).mean()), 4) for c in BALANCE_COLS},
            "negative_balance_rate": round(float((df[BALANCE_COLS] < 0).any(axis=1).mean()), 4),
            # In clean data an outgoing transaction reduces the sender balance by exactly the amount.
            "sender_balance_consistent_rate": round(float((f.loc[out_types, "balance_error_orig"].abs() < 1).mean()), 4),
        }
    ref, cur = stats(reference), stats(current)
    issues = []
    for c in BALANCE_COLS:
        if cur["zero_rate"][c] - ref["zero_rate"][c] > 0.2:
            issues.append(f"{c} is zero in {cur['zero_rate'][c]:.0%} of rows (reference {ref['zero_rate'][c]:.0%})")
    if ref["sender_balance_consistent_rate"] - cur["sender_balance_consistent_rate"] > 0.1:
        issues.append("sender balances no longer match transaction amounts")
    if cur["missing_rate"] > ref["missing_rate"] + 0.05:
        issues.append(f"missing values rose to {cur['missing_rate']:.0%}")
    return {"reference": ref, "current": cur, "issues": issues}


def performance(model: FraudModel, current_labeled: pd.DataFrame, reference_metrics: dict,
                reference_version: str | None = None) -> dict:
    cur = evaluate(model, current_labeled)
    proba = model.predict_proba(current_labeled)
    by_type = {}
    for t in TYPES:
        m = current_labeled["type"] == t
        y = current_labeled.loc[m, LABEL]
        flagged = proba[m.to_numpy()] >= model.threshold
        by_type[t] = {
            "n": int(m.sum()),
            "fraud_rate": round(float(y.mean()), 4) if m.any() else 0.0,
            "recall": round(float(flagged[y.to_numpy() == 1].mean()), 3) if (y == 1).any() else None,
            "flag_rate": round(float(flagged.mean()), 4) if m.any() else 0.0,
        }
    return {
        "live_model_version": model.version,
        "reference_model_version": reference_version or model.version,
        "reference": reference_metrics,
        "current": cur,
        "recall_drop": round(reference_metrics["recall"] - cur["recall"], 4),
        "precision_drop": round(reference_metrics["precision"] - cur["precision"], 4),
        "by_type": by_type,
    }


def run_check(model: FraudModel, reference: pd.DataFrame, current: pd.DataFrame, reference_metrics: dict,
              out_dir: Path, html: bool = True, reference_version: str | None = None) -> dict:
    """Run every check, write evidence JSON files, and return a compact status."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drift = drift_summary(reference, current, out_dir / "drift_report.html" if html else None)
    dq = data_quality(reference, current)
    perf = performance(model, current, reference_metrics, reference_version) if LABEL in current else None
    (out_dir / "drift.json").write_text(json.dumps(drift, indent=2, default=_np))
    (out_dir / "data_quality.json").write_text(json.dumps(dq, indent=2, default=_np))
    if perf is not None:
        (out_dir / "performance.json").write_text(json.dumps(perf, indent=2, default=_np))
    perf_alert = False
    if perf:
        # A drop only counts if it is bigger than 0.15 and than 2.5 standard errors, so a small
        # window with few confirmed frauds does not raise false alarms.
        c = perf["current"]
        n_fraud = max(1, round(c["fraud_rate"] * c["n"]))
        n_flag = max(1, round(n_fraud * c["recall"] / max(c["precision"], 1e-6)))
        se_r = (max(c["recall"], 0.05) * (1 - min(c["recall"], 0.95)) / n_fraud) ** 0.5
        se_p = (max(c["precision"], 0.05) * (1 - min(c["precision"], 0.95)) / n_flag) ** 0.5
        perf["recall_drop_significant"] = perf["recall_drop"] > max(0.15, 2.5 * se_r)
        perf["precision_drop_significant"] = perf["precision_drop"] > max(0.15, 2.5 * se_p)
        perf_alert = perf["recall_drop_significant"] or perf["precision_drop_significant"]
        (out_dir / "performance.json").write_text(json.dumps(perf, indent=2, default=_np))
    alert = bool(drift["dataset_drift"] or dq["issues"] or perf_alert)
    status = {
        "alert": alert,
        "drifted_features": drift["drifted_features"],
        "data_quality_issues": dq["issues"],
        "recall_drop": perf["recall_drop"] if perf else None,
        "precision_drop": perf["precision_drop"] if perf else None,
        "live_model_version": model.version,
    }
    (out_dir / "status.json").write_text(json.dumps(status, indent=2, default=_np))
    return status


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main() -> None:
    p = argparse.ArgumentParser(description="Compare recent traffic with the training reference")
    p.add_argument("--model", type=Path, default=Path("models/production/model.joblib"))
    p.add_argument("--reference", type=Path, default=Path("data/reference.parquet"))
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runtime/evidence"))
    a = p.parse_args()
    model = FraudModel.load(a.model)
    ref = pd.read_parquet(a.reference)
    cur = pd.read_parquet(a.current)
    status = run_check(model, ref, cur, model.metrics["holdout"], a.out)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
