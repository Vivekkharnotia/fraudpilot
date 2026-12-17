"""FraudPilot API and live demo.

Real endpoints:  POST /predict, POST /predict/batch, GET /health, GET /metrics (Prometheus)
Demo endpoints:  POST /demo/traffic, /demo/check, /demo/diagnose, /demo/reset, GET /report
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from typing import TYPE_CHECKING

from ..incidents import faulty_history_entry, faulty_release
from ..model import FraudModel, evaluate
from ..simulate import FEATURES, LABEL, SCENARIOS, generate

if TYPE_CHECKING:
    from ..explain import Explainer


def _root() -> Path:
    return Path(os.environ.get("FRAUDPILOT_ROOT", "."))


EVIDENCE = Path("/tmp/fraudpilot/evidence")
WINDOW = 5000
AGENT_DAILY_LIMIT = int(os.environ.get("AGENT_DAILY_LIMIT", "15"))

PRED = Counter("fraudpilot_predictions_total", "Transactions scored", ["source"])
FLAG = Counter("fraudpilot_flagged_total", "Transactions flagged as fraud", ["source"])
LAT = Histogram("fraudpilot_predict_seconds", "Scoring latency per request")
DRIFT = Gauge("fraudpilot_drift_share", "Share of features drifted in the latest check")
ALERT = Gauge("fraudpilot_alert", "1 if the latest monitoring check raised an alert")
RECALL = Gauge("fraudpilot_recent_recall", "Recall on recent labelled transactions")


class Txn(BaseModel):
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    oldbalance_orig: float
    newbalance_orig: float
    oldbalance_dest: float
    newbalance_dest: float
    account_age_days: int = Field(ge=0)
    txns_last_24h: int = Field(ge=0)
    new_device: int = Field(ge=0, le=1)


def _recall_by_type(model: FraudModel, df: pd.DataFrame) -> dict:
    proba = model.predict_proba(df)
    out = {}
    for t in ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]:
        m = (df["type"] == t).to_numpy() & (df[LABEL] == 1).to_numpy()
        out[t] = round(float((proba[m] >= model.threshold).mean()), 3) if m.sum() >= 5 else None
    return out


class State:
    def __init__(self) -> None:
        self.prod = FraudModel.load(_root() / "models/production/model.joblib")
        self.model = self.prod
        self.reference = pd.read_parquet(_root() / "data/reference.parquet")
        self.history_path = _root() / "models/production/deploy_history.json"
        self.release_by_type = _recall_by_type(self.prod, generate(20000, 99))
        self.window: deque = deque(maxlen=WINDOW)
        self.scenario = "baseline"
        self.last_status: dict | None = None
        self.last_diagnosis: dict | None = None
        self.agent_calls: deque = deque()
        self.lock = threading.Lock()
        self._faulty: FraudModel | None = None
        self._explainers: dict[str, "Explainer"] = {}

    def explainer(self) -> "Explainer":
        """SHAP explainer for whichever model is live (built once per model)."""
        from ..explain import Explainer

        if self.model.version not in self._explainers:
            self._explainers[self.model.version] = Explainer(self.model, self.reference)
        return self._explainers[self.model.version]

    def faulty_model(self) -> FraudModel:
        """A deliberately weak model that stands in for a bad release in the rollback demo."""
        if self._faulty is None:
            self._faulty = faulty_release(self.prod)
        return self._faulty


S: State | None = None
app = FastAPI(title="FraudPilot", version="0.1.0", docs_url="/swagger",
              description="Self-healing payment fraud detection with an AI ops agent. Built by Vivek Kharnotia.",
              contact={"name": "Vivek Kharnotia", "url": "https://vivekkharnotia.github.io"},
              license_info={"name": "MIT", "url": "https://github.com/Vivekkharnotia/fraudpilot/blob/main/LICENSE"})


@app.on_event("startup")
def _startup() -> None:
    global S, EVIDENCE
    EVIDENCE = Path(os.environ.get("FRAUDPILOT_EVIDENCE", "/tmp/fraudpilot/evidence"))
    S = State()
    EVIDENCE.mkdir(parents=True, exist_ok=True)


def _score(df: pd.DataFrame, source: str) -> np.ndarray:
    t0 = time.perf_counter()
    proba = S.model.predict_proba(df)
    LAT.observe(time.perf_counter() - t0)
    flagged = proba >= S.model.threshold
    PRED.labels(source).inc(len(df))
    FLAG.labels(source).inc(int(flagged.sum()))
    return proba


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": S.model.version, "threshold": round(S.model.threshold, 4)}


@app.post("/predict")
def predict(txn: Txn) -> dict:
    df = pd.DataFrame([txn.model_dump()])
    p = float(_score(df, "api")[0])
    return {"fraud_probability": round(p, 4), "flagged": p >= S.model.threshold, "model_version": S.model.version,
            "reasons": [r["text"] for r in S.explainer().reasons(df)[0]]}


@app.post("/predict/batch")
def predict_batch(txns: list[Txn]) -> dict:
    if not 0 < len(txns) <= 1000:
        raise HTTPException(400, "send between 1 and 1000 transactions")
    df = pd.DataFrame([t.model_dump() for t in txns])
    p = _score(df, "api")
    return {"results": [{"fraud_probability": round(float(x), 4), "flagged": bool(x >= S.model.threshold)} for x in p],
            "model_version": S.model.version}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ----------------------------- live demo -----------------------------------

@app.post("/demo/reset")
def demo_reset() -> dict:
    with S.lock:
        S.window.clear()
        S.model = S.prod
        S.scenario = "baseline"
        S.last_status = S.last_diagnosis = None
        shutil.rmtree(EVIDENCE, ignore_errors=True)
        EVIDENCE.mkdir(parents=True, exist_ok=True)
    return {"ok": True, "model_version": S.model.version}


@app.post("/demo/traffic")
def demo_traffic(scenario: str = "baseline", n: int = 2500) -> dict:
    """Simulate a batch of production traffic. Labels stand in for confirmed fraud reports."""
    if scenario not in SCENARIOS:
        raise HTTPException(400, f"scenario must be one of {list(SCENARIOS)}")
    n = max(500, min(n, 5000))
    with S.lock:
        S.scenario = scenario
        S.model = S.faulty_model() if scenario == "bad_model" else S.prod
        df = generate(n, int(time.time()) % 100000, scenario)
        p = _score(df, "demo")
        df["fraud_probability"] = p
        for rec in df.to_dict("records"):
            S.window.append(rec)
    from ..explain import summarise

    flagged = df[df["fraud_probability"] >= S.model.threshold]
    sample = pd.concat([flagged.head(12), df.sample(min(len(df), 30), random_state=1)]).drop_duplicates().head(36)
    sample = sample.sample(frac=1.0, random_state=2)
    ex = S.explainer()
    sample_reasons = ex.reasons(sample[FEATURES], top=2)
    feed = [{"type": r["type"], "amount": round(float(r["amount"]), 2), "hour": int(r["hour"]),
             "score": round(float(r["fraud_probability"]), 3), "flagged": bool(r["fraud_probability"] >= S.model.threshold),
             "fraud": bool(r[LABEL]), "reasons": [x["text"] for x in rs] if r["fraud_probability"] >= S.model.threshold else []}
            for (_, r), rs in zip(sample.iterrows(), sample_reasons)]
    why = summarise(ex.reasons(flagged[FEATURES].head(300))) if len(flagged) else []
    return {"scored": n, "flagged": int((p >= S.model.threshold).sum()), "window": len(S.window),
            "scenario": scenario, "model_version": S.model.version, "feed": feed, "why_flagged": why}


def _window_df() -> pd.DataFrame:
    if len(S.window) < 500:
        raise HTTPException(400, "send some traffic first (at least 500 transactions)")
    return pd.DataFrame(list(S.window))


def _write_history() -> None:
    hp = S.history_path
    hist = json.loads(hp.read_text()) if hp.exists() else []
    if S.model is not S.prod:
        hist = hist + [faulty_history_entry(hist)]
    (EVIDENCE / "deploy_history.json").write_text(json.dumps(hist, indent=2))


@app.post("/demo/check")
def demo_check() -> dict:
    from ..monitor import run_check

    with S.lock:
        cur = _window_df()
        ref_metrics = S.prod.metrics.get("holdout") or evaluate(S.prod, S.reference)
        status = run_check(S.model, S.reference, cur[FEATURES + [LABEL]], ref_metrics, EVIDENCE,
                            reference_version=S.prod.version)
        _write_history()
        drift = json.loads((EVIDENCE / "drift.json").read_text())
        perf = json.loads((EVIDENCE / "performance.json").read_text())
        DRIFT.set(drift["share_drifted"])
        ALERT.set(int(status["alert"]))
        RECALL.set(perf["current"]["recall"])
        by_type = {t: {"now": v["recall"], "release": S.release_by_type.get(t), "fraud_rate": v["fraud_rate"]}
                   for t, v in perf["by_type"].items()}
        S.last_status = {**status, "share_drifted": drift["share_drifted"],
                         "recall": perf["current"]["recall"], "precision": perf["current"]["precision"],
                         "ref_recall": ref_metrics["recall"], "ref_precision": ref_metrics["precision"],
                         "by_type": by_type, "n_features": len(drift["features"])}
    return S.last_status


@app.post("/demo/diagnose")
async def demo_diagnose() -> dict:
    if not (EVIDENCE / "status.json").exists():
        raise HTTPException(400, "run a monitoring check first")
    now = time.time()
    while S.agent_calls and now - S.agent_calls[0] > 86400:
        S.agent_calls.popleft()
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(503, "the AI agent is not configured on this server (no GROQ_API_KEY)")
    if len(S.agent_calls) >= AGENT_DAILY_LIMIT:
        raise HTTPException(429, "daily limit for agent runs reached on this demo; try again tomorrow")
    S.agent_calls.append(now)
    from ..agent.agent import diagnose_async

    try:
        d = await asyncio.wait_for(diagnose_async(str(EVIDENCE)), timeout=120)
    except Exception as e:  # surface a clean message to the demo page
        raise HTTPException(502, f"agent run failed: {type(e).__name__}: {str(e)[:200]}")
    S.last_diagnosis = d
    return d


@app.get("/report")
def report():
    p = EVIDENCE / "drift_report.html"
    if not p.exists():
        raise HTTPException(404, "no report yet; run a monitoring check")
    return FileResponse(p, media_type="text/html")


@app.get("/demo/state")
def demo_state() -> dict:
    return {"model_version": S.model.version, "production_version": S.prod.version, "window": len(S.window),
            "scenario": S.scenario, "last_status": S.last_status, "last_diagnosis": S.last_diagnosis,
            "agent_enabled": bool(os.environ.get("GROQ_API_KEY")),
            "threshold": round(S.prod.threshold, 3),
            "releases": [{k: h.get(k) for k in ("version", "released_at", "note", "trained_on")}
                         for h in (json.loads(S.history_path.read_text()) if S.history_path.exists() else [])],
            "scenarios": {k: v.description for k, v in SCENARIOS.items()}}


@app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
def api_docs() -> str:
    return (Path(__file__).parent / "docs.html").read_text()


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return (Path(__file__).parent / "dashboard.html").read_text()
