"""Training pipeline: simulate -> train -> gate -> promote.

Every step is a small CLI command so DVC (dvc.yaml) and GitHub Actions can run them.

  python -m fraudpilot.pipeline simulate
  python -m fraudpilot.pipeline train
  python -m fraudpilot.pipeline gate
  python -m fraudpilot.pipeline promote
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from .model import FraudModel, evaluate, fit
from .simulate import generate

DATA = Path("data")
CAND = Path("models/candidate")
PROD = Path("models/production")


def params() -> dict:
    return yaml.safe_load(Path("params.yaml").read_text())


FEEDBACK = Path("feedback.yaml")


def _feedback() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Recent labelled production traffic (confirmed fraud / genuine), split into train and test halves.

    feedback.yaml is the versioned record of which labelled batches each retrain used. In this
    project the batches come from the simulator, so the file stores how to regenerate them exactly.
    """
    batches = (yaml.safe_load(FEEDBACK.read_text()) or {}).get("batches", []) if FEEDBACK.exists() else []
    if not batches:
        return None, None
    fb = pd.concat([generate(b["n"], b["seed"], b["scenario"], severity=b.get("severity", 1.0)) for b in batches],
                   ignore_index=True).sample(frac=1.0, random_state=0)
    half = len(fb) // 2
    return fb.iloc[:half].reset_index(drop=True), fb.iloc[half:].reset_index(drop=True)


def cmd_simulate(p: dict) -> None:
    d = p["data"]
    DATA.mkdir(exist_ok=True)
    for name, n, seed in [("train", d["n_train"], d["seed"]), ("valid", d["n_valid"], d["seed"] + 1),
                          ("holdout", d["n_holdout"], d["seed"] + 2)]:
        generate(n, seed).to_parquet(DATA / f"{name}.parquet", index=False)
    # Reference sample the monitor compares live traffic against.
    pd.read_parquet(DATA / "train.parquet").sample(d["n_reference"], random_state=0).to_parquet(
        DATA / "reference.parquet", index=False)
    print("simulated train/valid/holdout/reference")


def _eval_sets() -> dict[str, pd.DataFrame]:
    sets = {"holdout": pd.read_parquet(DATA / "holdout.parquet")}
    _, fb_test = _feedback()
    if fb_test is not None:
        sets["recent"] = fb_test
    return sets


def cmd_train(p: dict) -> None:
    import mlflow

    train = pd.read_parquet(DATA / "train.parquet")
    valid = pd.read_parquet(DATA / "valid.parquet")
    fb_train, _ = _feedback()
    if fb_train is not None:
        # Most recent labelled traffic goes into training; a slice also joins validation so the
        # decision threshold is calibrated on today's mix of fraud, not only the old one.
        cut = int(len(fb_train) * 0.75)
        train = pd.concat([train, fb_train.iloc[:cut]], ignore_index=True)
        valid = pd.concat([valid, fb_train.iloc[cut:]], ignore_index=True)
    version = dt.datetime.now(dt.timezone.utc).strftime("v%Y%m%d-%H%M%S")

    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment("fraudpilot")
    with mlflow.start_run(run_name=version) as run:
        mlflow.log_params({**p["model"], "n_train": len(train), "with_feedback": fb_train is not None})
        model = fit(train, valid, p["model"], version=version)
        model.metrics = {name: evaluate(model, df) for name, df in _eval_sets().items()}
        for name, m in model.metrics.items():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in m.items() if k in ("pr_auc", "precision", "recall")})
        mlflow.log_metric("threshold", model.threshold)
        CAND.mkdir(parents=True, exist_ok=True)
        model.save(CAND / "model.joblib")
        mlflow.log_artifact(str(CAND / "model.joblib"))
        info = {"version": version, "mlflow_run_id": run.info.run_id, "threshold": model.threshold,
                "metrics": model.metrics}
    (CAND / "metrics.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def cmd_gate(p: dict) -> None:
    """Compare candidate and production on the same evaluation sets. Writes models/candidate/gate.json."""
    g = p["gate"]
    cand = FraudModel.load(CAND / "model.joblib")
    prod_path = PROD / "model.joblib"
    prod = FraudModel.load(prod_path) if prod_path.exists() else None
    report, ok = {"candidate": cand.version, "production": prod.version if prod else None, "sets": {}}, True
    reasons = []
    for name, df in _eval_sets().items():
        c = evaluate(cand, df)
        r = {"candidate": c}
        if c["precision"] < g["min_precision"]:
            ok = False
            reasons.append(f"{name}: precision {c['precision']} below {g['min_precision']}")
        if prod:
            pr = evaluate(prod, df)
            r["production"] = pr
            if c["pr_auc"] < pr["pr_auc"] - g["max_pr_auc_drop"]:
                ok = False
                reasons.append(f"{name}: PR-AUC {c['pr_auc']} worse than production {pr['pr_auc']}")
            if c["recall"] < pr["recall"] - g["max_recall_drop"]:
                ok = False
                reasons.append(f"{name}: recall {c['recall']} worse than production {pr['recall']}")
        report["sets"][name] = r
    report["passed"] = ok
    report["reasons"] = reasons or ["candidate is within tolerance of production on every evaluation set"]
    (CAND / "gate.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def cmd_promote(p: dict) -> None:
    gate = json.loads((CAND / "gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("gate failed; not promoting: " + "; ".join(gate["reasons"]))
    PROD.mkdir(parents=True, exist_ok=True)
    hist_path = PROD / "deploy_history.json"
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else []
    if (PROD / "model.joblib").exists():
        prev = Path("models/previous")
        prev.mkdir(parents=True, exist_ok=True)
        shutil.copy(PROD / "model.joblib", prev / "model.joblib")
    shutil.copy(CAND / "model.joblib", PROD / "model.joblib")
    info = json.loads((CAND / "metrics.json").read_text())
    hist.append({"version": info["version"], "released_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 "holdout": info["metrics"]["holdout"], "recent": info["metrics"].get("recent"),
                 "mlflow_run_id": info["mlflow_run_id"],
                 "trained_on": sorted({b["scenario"] for b in (yaml.safe_load(FEEDBACK.read_text()) or {}).get("batches", [])})
                 if FEEDBACK.exists() else []})
    hist_path.write_text(json.dumps(hist[-10:], indent=2))
    (PROD / "metrics.json").write_text(json.dumps(info, indent=2))
    print(f"promoted {info['version']} to production")


def add_feedback(scenario: str, seed: int, n: int = 40000, severity: float = 1.0) -> None:
    doc = (yaml.safe_load(FEEDBACK.read_text()) or {}) if FEEDBACK.exists() else {}
    doc.setdefault("batches", []).append({"scenario": scenario, "seed": seed, "n": n, "severity": severity,
                                         "added_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    FEEDBACK.write_text(yaml.safe_dump(doc, sort_keys=False))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["simulate", "train", "gate", "promote", "add-feedback"])
    a.add_argument("--scenario", default="baseline")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--n", type=int, default=40000)
    args = a.parse_args()
    if args.step == "add-feedback":
        add_feedback(args.scenario, args.seed, args.n)
        return
    globals()[f"cmd_{args.step}"](params())


if __name__ == "__main__":
    main()
