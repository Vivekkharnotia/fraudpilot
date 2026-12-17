"""Simple rule-based baseline: "if drift or a performance drop, retrain".

This is what many monitoring setups do by default. The agent is evaluated against it to show
whether reasoning over the evidence actually adds anything.
"""
from __future__ import annotations

import json
from pathlib import Path


def diagnose(evidence_dir: str) -> dict:
    s = json.loads((Path(evidence_dir) / "status.json").read_text())
    if s["alert"]:
        return {"cause": "fraud_pattern_shift", "action": "retrain"}
    return {"cause": "none", "action": "monitor"}


def diagnose_cascade(evidence_dir: str) -> dict:
    """A stronger, hand-coded baseline: the same ordered decision rules the agent is given,
    applied directly to the evidence files with no language model. Used in the paper to separate
    what the rules contribute from what the agent contributes."""
    d = Path(evidence_dir)
    dq = json.loads((d / "data_quality.json").read_text())
    perf = json.loads((d / "performance.json").read_text())
    drift = json.loads((d / "drift.json").read_text())
    perf_drop = perf.get("recall_drop_significant") or perf.get("precision_drop_significant")
    newer_release = perf["live_model_version"] != perf["reference_model_version"]
    if dq["issues"]:
        return {"cause": "data_quality_issue", "action": "fix_data_pipeline"}
    if newer_release and perf_drop:
        return {"cause": "bad_model_release", "action": "rollback"}
    if perf.get("recall_drop_significant"):
        return {"cause": "fraud_pattern_shift", "action": "retrain"}
    if drift["drifted_features"]:
        return {"cause": "legitimate_seasonal_shift", "action": "monitor"}
    return {"cause": "none", "action": "monitor"}
