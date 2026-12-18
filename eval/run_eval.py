"""Score the ops agent (and the rule baseline) on the evaluation cases.

    python eval/run_eval.py --cases eval/cases            # agent, needs GROQ_API_KEY
    python eval/run_eval.py --cases eval/cases --rules     # rule baseline only
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path


MAX_WAIT = 4.5 * 3600   # total time the whole run may wait for the daily cap; leaves time to save before the job limit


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
    p.add_argument("--resume", type=Path, default=None,
                   help="reuse finished cases from an earlier (partial) results file; only the rest are sent to the model")
    p.add_argument("--per-scenario", type=int, default=0,
                   help="evaluate only the first N cases of each scenario (keeps free-tier usage low)")
    a = p.parse_args()
    cases = json.loads((a.cases / "cases.json").read_text())
    if a.per_scenario:
        # Interleave severities so a small sample still covers mild and strong incidents.
        picked, seen = [], {}
        for c in sorted(cases, key=lambda c: (c["scenario"], c["id"].split("-")[-1], c["severity"])):
            if seen.get(c["scenario"], 0) < a.per_scenario:
                picked.append(c)
                seen[c["scenario"]] = seen.get(c["scenario"], 0) + 1
        cases = picked
    from fraudpilot.agent import rules

    base = []
    for c in cases:
        r = rules.diagnose(str(a.cases / c["id"]))
        base.append({**c, "pred_action": r["action"], "pred_cause": r["cause"]})
    result = {"rule_baseline": score(base)}
    if not a.rules:
        if not os.environ.get("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY not set; use --rules for the baseline only")
        import asyncio

        done = {}
        if a.resume and a.resume.exists():
            for r in json.loads(a.resume.read_text()).get("agent_cases", []):
                if r["pred_action"] != "error":
                    done[r["id"]] = r
        todo = [c for c in cases if c["id"] not in done]
        print(f"reusing {len(cases) - len(todo)} finished cases, running {len(todo)}", flush=True)
        rows, tools, secs = [], Counter(), []
        asyncio.run(_run_agent(todo, a.cases, rows, tools, secs))
        by_id = {r["id"]: r for r in rows} | done
        rows = [by_id[c["id"]] for c in cases]
        secs = [r["seconds"] for r in rows if r.get("seconds")] or [0]
        result["agent"] = {**score(rows), "avg_seconds": round(sum(secs) / len(secs), 1),
                           "avg_tool_calls": round(sum(len(r["tools"]) for r in rows) / len(rows), 1),
                           "errors": sum(r["pred_action"] == "error" for r in rows),
                           "avg_llm_calls": round(sum(r.get("llm_calls", 0) for r in rows) / len(rows), 1),
                           "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")}
        result["agent_cases"] = rows
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "agent_cases"}, indent=2))


async def _run_agent(cases, root, rows, tools, secs) -> None:
    """Run every case in one event loop with one LLM client (avoids closed-loop errors)."""
    import asyncio

    from fraudpilot.agent.agent import _llm, diagnose_async

    llm = _llm()
    waited = 0.0
    for c in cases:
        d = None
        attempt = 0
        while attempt < 3:
            try:
                d = await diagnose_async(str(root / c["id"]), llm=llm)
                break
            except Exception as e:  # rate limits or a malformed answer: retry, then count as wrong
                while isinstance(e, BaseExceptionGroup) and e.exceptions:
                    e = e.exceptions[0]
                err = f"{type(e).__name__}: {str(e)[:300]}"
                m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", str(e))
                if "RateLimit" in type(e).__name__ and m and waited < MAX_WAIT:
                    # Daily request cap: wait until the oldest requests leave the 24-hour window.
                    wait = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3)) + 30
                    wait = min(wait, MAX_WAIT - waited)
                    print(f"  rate limited; waiting {wait / 60:.0f} min", flush=True)
                    waited += wait
                    await asyncio.sleep(wait)
                    continue
                attempt += 1
                await asyncio.sleep(10 * attempt)
        if d is None:
            d = {"action": "error", "cause": "error", "tool_calls": [], "seconds": 0, "summary": err}
        rows.append({**c, "pred_action": d["action"], "pred_cause": d["cause"], "summary": d.get("summary", ""),
                     "llm_calls": d.get("llm_calls", 0), "seconds": d["seconds"],
                     "tools": [t["tool"] for t in d["tool_calls"]]})
        tools.update(t["tool"] for t in d["tool_calls"])
        secs.append(d["seconds"])
        note = f"  ({d['summary']})" if d["action"] == "error" else ""
        print(f"{c['id']:<28} truth={c['action']:<18} agent={d['action']:<18} {d['seconds']}s{note}", flush=True)
        await asyncio.sleep(15)   # free tier: 8K tokens per minute


if __name__ == "__main__":
    main()
