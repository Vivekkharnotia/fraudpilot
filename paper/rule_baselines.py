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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, default=ROOT / "eval" / "cases")
    a = p.parse_args()
    cases = json.loads((a.cases / "cases.json").read_text())
    out = {}
    for name, fn in [("naive", rules.diagnose), ("cascade", rules.diagnose_cascade)]:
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
