"""Score the two rule baselines on the agent evaluation cases.

    python eval/build_cases.py --out eval/cases
    python paper/rule_baselines.py --cases eval/cases

Writes paper/results/rule_cases.json with per-case predictions of the retrain-on-alert rule
("naive") and the hand-written cascade of the agent's ordered rules ("cascade").
"""
import argparse
import json
from pathlib import Path

from fraudpilot.agent import rules

ROOT = Path(__file__).resolve().parents[1]


def _ev(d: Path):
    dq = json.loads((d / "data_quality.json").read_text())
    perf = json.loads((d / "performance.json").read_text())
    drift = json.loads((d / "drift.json").read_text())
    st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
    return dq, perf, drift, st


def _act(cause):
    return {"data_quality_issue": "fix_data_pipeline", "bad_model_release": "rollback",
            "fraud_pattern_shift": "retrain", "legitimate_seasonal_shift": "monitor", "none": "monitor"}[cause]


def variant(d: Path, name: str) -> dict:
    """Ablations of the ordered rules, all reading the same evidence files."""
    dq, perf, drift, _ = _ev(d)
    issue = bool(dq["issues"])
    rec = bool(perf.get("recall_drop_significant"))
    drop = rec or bool(perf.get("precision_drop_significant"))
    newer = perf["live_model_version"] != perf["reference_model_version"]
    drifted = bool(drift["drifted_features"])
    if name == "retrain_on_drift":
        c = "fraud_pattern_shift" if drifted else "none"
    elif name == "retrain_on_recall_drop":
        c = "fraud_pattern_shift" if rec else "none"
    elif name == "cascade_without_release_check":
        c = ("data_quality_issue" if issue else "fraud_pattern_shift" if rec else
             "legitimate_seasonal_shift" if drifted else "none")
    elif name == "cascade_without_quality_check":
        c = ("bad_model_release" if newer and drop else "fraud_pattern_shift" if rec else
             "legitimate_seasonal_shift" if drifted else "none")
    elif name == "cascade_drift_before_performance":
        c = ("data_quality_issue" if issue else "bad_model_release" if newer and drop else
             "legitimate_seasonal_shift" if drifted else "fraud_pattern_shift" if rec else "none")
    else:
        raise ValueError(name)
    return {"cause": c, "action": _act(c)}


VARIANTS = ["retrain_on_drift", "retrain_on_recall_drop", "cascade_without_release_check",
            "cascade_without_quality_check", "cascade_drift_before_performance"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, default=ROOT / "eval" / "cases")
    a = p.parse_args()
    cases = json.loads((a.cases / "cases.json").read_text())
    out = {}
    fns = [("naive", rules.diagnose), ("cascade", rules.diagnose_cascade)] + [
        (v, lambda path, v=v: variant(Path(path), v)) for v in VARIANTS]
    for name, fn in fns:
        out[name] = []
        for c in cases:
            r = fn(str(a.cases / c["id"]))
            out[name].append({"id": c["id"], "scenario": c["scenario"], "action": c["action"], "cause": c["cause"],
                              "pred_action": r["action"], "pred_cause": r["cause"]})
        rows = out[name]
        print(name, "action", sum(r["pred_action"] == r["action"] for r in rows), "cause",
              sum(r["pred_cause"] == r["cause"] for r in rows), "of", len(rows))
    (ROOT / "paper" / "results" / "rule_cases.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
