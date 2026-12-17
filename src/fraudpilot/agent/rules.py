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
