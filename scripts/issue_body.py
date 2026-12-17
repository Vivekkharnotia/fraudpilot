"""Write the GitHub issue body for an alert, with the agent's diagnosis and a machine-readable plan."""
import json
import sys
from pathlib import Path

ev, diag_path, scenario, run_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
d = json.loads(Path(diag_path).read_text())
s = json.loads((ev / "status.json").read_text())
perf = json.loads((ev / "performance.json").read_text()) if (ev / "performance.json").exists() else {}
actions = {"retrain": "Retrain on recent labelled data (promoted only if it passes the gate)",
           "rollback": "Roll back to the previous production model",
           "fix_data_pipeline": "Fix the upstream data feed. Do not retrain on broken data",
           "monitor": "No change. Keep monitoring"}
print(f"""## What the monitor saw
- Drifted features: {', '.join(s['drifted_features']) or 'none'}
- Data quality issues: {'; '.join(s['data_quality_issues']) or 'none'}
- Recall change vs release: {-(s['recall_drop'] or 0) * 100:+.1f} percentage points
- Precision change vs release: {-(s['precision_drop'] or 0) * 100:+.1f} percentage points

## AI ops agent diagnosis
**Cause:** {d['cause'].replace('_', ' ')}  
**Recommended action:** {actions.get(d['action'], d['action'])}  
**Confidence:** {d.get('confidence', 0):.0%}

{d.get('summary', '')}

""" + "\n".join(f"- {e}" for e in d.get("evidence", [])) + f"""

Tools used: {' → '.join(t['tool'] for t in d.get('tool_calls', [])) or 'n/a'}

## Approve
Add the **approved** label to run the recommended action. Close the issue to reject it.
Evidence files and the Evidently drift report are attached to [this workflow run](../actions/runs/{run_id}).

<!-- fraudpilot-plan: {json.dumps({"action": d["action"], "scenario": scenario, "seed": int(run_id) % 100000,
                                   "target_version": perf.get("reference_model_version")})} -->""")
