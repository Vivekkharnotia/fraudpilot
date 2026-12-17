"""MCP tool server that gives the ops agent read-only access to monitoring evidence.

The agent can only *read* evidence through these tools. It cannot retrain,
deploy or roll back anything; those steps need a human to approve them.

Run standalone:  python -m fraudpilot.agent.mcp_server
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fraudpilot-ops", log_level="WARNING")


def _dir() -> Path:
    return Path(os.environ.get("FRAUDPILOT_EVIDENCE", "runtime/evidence"))


def _load(name: str):
    p = _dir() / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


@mcp.tool()
def get_monitoring_status() -> str:
    """Overall result of the latest monitoring check: whether an alert fired, which input
    features drifted, data quality issues, and the change in recall and precision on labelled
    transactions. Call this first."""
    s = _load("status.json")
    return json.dumps(s) if s else "No monitoring check has run yet."


@mcp.tool()
def get_feature_drift(feature: str = "") -> str:
    """Drift details per input feature (Evidently drift score, threshold, and how the median
    moved). Pass a feature name for one feature, or leave empty for a short table of all of them.
    Features: type, amount, hour, oldbalance_orig, newbalance_orig, oldbalance_dest,
    newbalance_dest, account_age_days, txns_last_24h, new_device."""
    d = _load("drift.json")
    if not d:
        return "No drift report available."
    feats = d["features"]
    if feature:
        if feature not in feats:
            return f"Unknown feature '{feature}'. Known: {', '.join(feats)}"
        return json.dumps({feature: feats[feature]})
    rows = {k: {"drifted": v["drifted"], "score": round(v["score"], 4),
                **({"change_pct": v["change_pct"]} if "change_pct" in v else {})} for k, v in feats.items()}
    return json.dumps({"share_drifted": d["share_drifted"], "features": rows})


@mcp.tool()
def get_data_quality() -> str:
    """Data quality checks on recent traffic versus the reference: missing values, share of zero
    balances, negative balances, and whether sender balances still match transaction amounts.
    Use this to tell a broken upstream data feed apart from real behaviour change."""
    d = _load("data_quality.json")
    return json.dumps(d) if d else "No data quality report available."


@mcp.tool()
def get_model_performance(by_type: bool = True) -> str:
    """Model performance on recent labelled transactions (confirmed fraud and confirmed genuine)
    compared with the performance measured when the model was released. With by_type=True also
    shows fraud rate, recall and flag rate for each transaction type (PAYMENT, TRANSFER,
    CASH_OUT, CASH_IN, DEBIT)."""
    d = _load("performance.json")
    if not d:
        return "No labelled performance data available."
    keep = ("pr_auc", "precision", "recall", "fraud_rate")
    out = {
        "live_model_version": d.get("live_model_version"),
        "reference": {k: d["reference"][k] for k in keep if k in d["reference"]},
        "current": {k: d["current"][k] for k in keep if k in d["current"]},
        "recall_drop": d["recall_drop"], "precision_drop": d["precision_drop"],
        "recall_drop_significant": d.get("recall_drop_significant"),
        "precision_drop_significant": d.get("precision_drop_significant"),
    }
    if by_type:
        out["by_type"] = {t: {k: v for k, v in r.items() if k != "n"} for t, r in d["by_type"].items()}
    return json.dumps(out)


@mcp.tool()
def get_deploy_history() -> str:
    """Recent model releases: version, release time, and the metrics each version scored on the
    holdout set before release. Use this to check whether a problem started with a new release."""
    hist = _load("deploy_history.json")
    if not hist:
        return "No deploy history available."
    status = _load("status.json") or {}
    perf = _load("performance.json") or {}
    live = status.get("live_model_version") or perf.get("live_model_version")
    ref = perf.get("reference_model_version")
    newer = [h["version"] for h in hist if ref and h["version"] != ref and hist.index(h) > next(
        (i for i, x in enumerate(hist) if x["version"] == ref), len(hist))]
    return json.dumps({
        "live_model_version": live,
        "reference_model_version": ref,
        "live_model_released_after_reference": bool(live and ref and live != ref),
        "releases_after_reference": newer,
        "releases": [{k: h.get(k) for k in ("version", "released_at", "note") if h.get(k)} for h in hist[-5:]],
    })


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
