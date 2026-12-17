"""Extract the approved plan from the issue body and print it as GitHub step outputs."""
import json
import os
import re

m = re.search(r"<!-- fraudpilot-plan: (\{.*?\}) -->", os.environ["BODY"])
if not m:
    raise SystemExit("no fraudpilot plan found in the issue body")
plan = json.loads(m.group(1))
assert plan["action"] in {"retrain", "rollback", "fix_data_pipeline", "monitor"}
for k, v in plan.items():
    print(f"{k}={v}")
