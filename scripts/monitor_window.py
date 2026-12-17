"""Run the monitoring check on a window of traffic (used by the Monitor workflow)."""
import argparse
import json
from pathlib import Path

import pandas as pd

from fraudpilot.incidents import faulty_history_entry, faulty_release
from fraudpilot.model import FraudModel
from fraudpilot.monitor import run_check
from fraudpilot.simulate import FEATURES, LABEL

p = argparse.ArgumentParser()
p.add_argument("--scenario", default="baseline")
p.add_argument("--current", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

prod = FraudModel.load("models/production/model.joblib")
hist = json.loads(Path("models/production/deploy_history.json").read_text())
model = prod
if a.scenario == "bad_model":   # simulate a faulty release being live
    model = faulty_release(prod)
    hist = hist + [faulty_history_entry(hist)]
cur = pd.read_parquet(a.current)
status = run_check(model, pd.read_parquet("data/reference.parquet"), cur[FEATURES + [LABEL]], prod.metrics["holdout"], a.out,
                   reference_version=prod.version)
(a.out / "deploy_history.json").write_text(json.dumps(hist, indent=2))
print(json.dumps(status, indent=2))
