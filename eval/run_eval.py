"""Score the ops agent (and the rule baseline) on the evaluation cases.

    python eval/run_eval.py --cases eval/cases            # agent, needs GROQ_API_KEY
    python eval/run_eval.py --cases eval/cases --rules     # rule baseline only
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path


def score(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "cases": n,
        "action_accuracy": round(sum(r["pred_action"] == r["action"] for r in rows) / n, 3),
        "cause_accuracy": round(sum(r["pred_cause"] == r["cause"] for r in rows) / n, 3),
        # The costly mistake: retraining on broken data or after a bad release.
        "harmful_retrains": sum(r["pred_action"] == "retrain" and r["action"] in ("fix_data_pipeline", "rollback")
                                for r in rows),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, default=Path("eval/cases"))
    p.add_argument("--rules", action="store_true")
    p.add_argument("--out", type=Path, default=Path("eval/results.json"))
    a = p.parse_args()
    cases = json.loads((a.cases / "cases.json").read_text())
    from fraudpilot.agent import rules

    base = []
    for c in cases:
        r = rules.diagnose(str(a.cases / c["id"]))
        base.append({**c, "pred_action": r["action"], "pred_cause": r["cause"]})
    result = {"rule_baseline": score(base)}
    if not a.rules:
        if not os.environ.get("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY not set; use --rules for the baseline only")
        from fraudpilot.agent.agent import diagnose

        rows, tools, secs = [], Counter(), []
        for c in cases:
            try:
                d = diagnose(str(a.cases / c["id"]))
            except Exception as e:  # count a failed run as a wrong answer
                d = {"action": "error", "cause": "error", "tool_calls": [], "seconds": 0, "summary": str(e)[:200]}
            rows.append({**c, "pred_action": d["action"], "pred_cause": d["cause"], "summary": d.get("summary", ""),
                         "tools": [t["tool"] for t in d["tool_calls"]]})
            tools.update(t["tool"] for t in d["tool_calls"])
            secs.append(d["seconds"])
            print(f"{c['id']:<28} truth={c['action']:<18} agent={d['action']:<18} {d['seconds']}s")
            time.sleep(2)   # stay inside free-tier rate limits
        result["agent"] = {**score(rows), "avg_seconds": round(sum(secs) / len(secs), 1),
                           "avg_tool_calls": round(sum(len(r["tools"]) for r in rows) / len(rows), 1),
                           "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")}
        result["agent_cases"] = rows
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "agent_cases"}, indent=2))


if __name__ == "__main__":
    main()
