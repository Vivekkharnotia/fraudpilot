"""Build the agent evaluation set: one evidence folder per (scenario, severity, seed).

Each case records the ground-truth cause and action from the simulator, so the agent's
diagnosis can be scored automatically. Run from the repo root:
    python eval/build_cases.py --out eval/cases
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from fraudpilot.incidents import faulty_history_entry, faulty_release
from fraudpilot.model import FraudModel
from fraudpilot.monitor import run_check
from fraudpilot.simulate import FEATURES, LABEL, SCENARIOS, generate

SEVERITIES = [0.6, 1.0]
SEEDS = [1, 2, 3]   # 6 scenarios x 2 severities x 3 seeds = 36 cases


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("eval/cases"))
    p.add_argument("--n", type=int, default=8000)
    a = p.parse_args()
    prod = FraudModel.load("models/production/model.joblib")
    bad = faulty_release(prod)
    ref = pd.read_parquet("data/reference.parquet")
    hist = json.loads(Path("models/production/deploy_history.json").read_text())
    ref_metrics = prod.metrics["holdout"]
    shutil.rmtree(a.out, ignore_errors=True)
    cases = []
    for name, sc in SCENARIOS.items():
        sevs = [1.0] if name in ("baseline", "bad_model") else SEVERITIES
        seeds = [1, 2, 3, 4, 5, 6] if name in ("baseline", "bad_model") else SEEDS
        for sev in sevs:
            for seed in seeds:
                cid = f"{name}-s{int(sev * 10)}-{seed}"
                d = a.out / cid
                cur = generate(a.n, 1000 + seed, name, severity=sev)
                model = bad if name == "bad_model" else prod
                status = run_check(model, ref, cur[FEATURES + [LABEL]], ref_metrics, d, html=False,
                                   reference_version=prod.version)
                h = hist + ([faulty_history_entry(hist)] if name == "bad_model" else [])
                (d / "deploy_history.json").write_text(json.dumps(h, indent=2))
                cases.append({"id": cid, "scenario": name, "severity": sev, "cause": sc.cause,
                              "action": sc.action, "alert": status["alert"]})
    (a.out / "cases.json").write_text(json.dumps(cases, indent=2))
    print(f"built {len(cases)} cases in {a.out}")


if __name__ == "__main__":
    main()
