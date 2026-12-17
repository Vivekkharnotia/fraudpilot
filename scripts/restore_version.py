"""Roll production back to a given model version, found in git history.

Prints "already-live" if production already serves that version (for example when the faulty
release was never committed), "restored <sha>" when files were restored, or "not-found".
"""
import json
import subprocess
import sys
from pathlib import Path

target = sys.argv[1]
metrics = Path("models/production/metrics.json")
if json.loads(metrics.read_text())["version"] == target:
    print("already-live")
    sys.exit(0)
shas = subprocess.run(["git", "log", "--format=%H", "--", str(metrics)], capture_output=True, text=True,
                      check=True).stdout.split()
for sha in shas:
    blob = subprocess.run(["git", "show", f"{sha}:{metrics}"], capture_output=True, text=True)
    if blob.returncode == 0 and json.loads(blob.stdout).get("version") == target:
        subprocess.run(["git", "checkout", sha, "--", "models/production/model.joblib", str(metrics)], check=True)
        print(f"restored {sha}")
        sys.exit(0)
print("not-found")
