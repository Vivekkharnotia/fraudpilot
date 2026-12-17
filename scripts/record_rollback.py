"""Add a rollback entry to the deploy history."""
import datetime as dt
import json
import sys
from pathlib import Path

p = Path("models/production/deploy_history.json")
hist = json.loads(p.read_text())
m = json.loads(Path("models/production/metrics.json").read_text())
hist.append({"version": m["version"], "released_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "holdout": m["metrics"]["holdout"], "note": f"rollback to model from commit {sys.argv[1][:7]}"})
p.write_text(json.dumps(hist[-10:], indent=2))
