"""Markdown summary of the agent evaluation for the GitHub job summary."""
import json
import sys

r = json.load(open(sys.argv[1]))
rows = [("Rule baseline (retrain on any alert)", r["rule_baseline"])]
if "agent" in r:
    rows.append((f"AI ops agent ({r['agent']['model']})", r["agent"]))
print("## Agent evaluation\n\n| Method | Cases | Correct action | Correct cause | Harmful retrains |\n|---|---|---|---|---|")
for name, m in rows:
    print(f"| {name} | {m['cases']} | {m['action_accuracy']:.0%} | {m['cause_accuracy']:.0%} | {m['harmful_retrains']} |")
if "agent" in r:
    print(f"\nAverage {r['agent']['avg_tool_calls']} MCP tool calls, {r['agent'].get('avg_llm_calls', '?')} LLM calls "
          f"and {r['agent']['avg_seconds']}s per diagnosis.")
    wrong = [c for c in r["agent_cases"] if c["pred_action"] != c["action"]]
    if wrong:
        print("\n### Wrong calls\n")
        for c in wrong:
            print(f"- `{c['id']}`: expected {c['action']}, agent said {c['pred_action']}")
