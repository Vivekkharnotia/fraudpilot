# FraudPilot

**Self-healing payment fraud detection: an MLOps pipeline with an AI ops agent.**

Fraud models get worse silently. Fraudsters change tactics, upstream data feeds break, and a
bad release can slip through. FraudPilot watches its own model, and when something goes wrong an
AI agent investigates the evidence, works out *why*, and recommends the fix: retrain, roll back,
fix the data feed, or do nothing. A human approves, and the pipeline carries it out. A new model
only reaches production if it beats the current one.

**Live demo:** [fraudpilot.onrender.com](https://fraudpilot.onrender.com) (free instance: the first visit may take a minute to wake up) · **Stack:** Python, scikit-learn, MLflow, DVC, FastAPI,
Docker, GitHub Actions, Evidently, Prometheus, LangGraph, MCP, Groq

```mermaid
flowchart LR
    T[Payment traffic] --> API[FastAPI model service]
    API --> M[Monitor<br/>Evidently drift + data quality + recall/precision]
    M -- alert --> A[AI ops agent<br/>LangGraph + MCP tools]
    A --> I[GitHub issue<br/>diagnosis + plan]
    I -- human adds 'approved' --> H[Heal workflow]
    H -- retrain --> P[DVC pipeline<br/>train -> MLflow -> gate]
    P -- passes gate --> D[Promote + redeploy]
    H -- rollback --> D
    D --> API
```

## How the self-healing loop works

1. **Serve.** A FastAPI service scores transactions (`POST /predict`) and exposes Prometheus metrics (`GET /metrics`).
2. **Monitor.** The monitor compares a window of recent traffic with the training reference:
   Evidently drift per feature, data quality checks (zero or inconsistent balances, missing values),
   and recall and precision on recently confirmed fraud. Performance alerts need a drop larger than
   15 points *and* 2.5 standard errors, so small windows do not cause false alarms.
3. **Diagnose.** On an alert, the agent (a LangGraph state graph: gather → reason → drill down →
   submit) investigates through a read-only MCP tool server (`get_monitoring_status`,
   `get_feature_drift`, `get_data_quality`, `get_model_performance`, `get_deploy_history`) and
   returns a structured diagnosis: cause, action, confidence and evidence. It cannot change
   anything itself.
4. **Approve.** The Monitor workflow opens a GitHub issue with the diagnosis. Adding the
   `approved` label starts the Heal workflow.
5. **Heal.** For `retrain`, the labelled batch is recorded in `feedback.yaml`, `dvc repro` rebuilds
   the data and trains a candidate (every run tracked in MLflow), and the **promotion gate** compares
   candidate and production on the same old and recent evaluation sets. Only a candidate that is at
   least as good on recent data, and within 0.5 PR-AUC points on the old holdout, is committed, and the workflow triggers a Render redeploy. For `rollback`, the previous
   model is restored from git history.

## Why an agent and not a rule?

The usual rule is "retrain when drift is detected". That is wrong in two common cases: retraining
on a broken data feed teaches the model garbage, and retraining after a bad release hides the real
problem. A festival sale also causes drift without making the model worse.

The agent is scored on simulated incidents with known causes (`eval/`), across six situations:

| Situation | What changes | Correct action |
|---|---|---|
| Normal day | nothing | monitor |
| Smurfing | fraud moves to many small, rapid cash-outs | retrain |
| Fake merchants | fraud appears in PAYMENT transactions | retrain |
| Festival sale | genuine amounts and evening activity rise | monitor |
| Balance bug | upstream feed sends zero balances | fix data pipeline |
| Bad release | a faulty model version goes live | rollback |

Latest run (24 incidents, 4 per situation, `openai/gpt-oss-20b` on Groq):

| Method | Correct action | Correct cause | Harmful retrains* |
|---|---|---|---|
| Rule baseline (retrain on any alert) | 50% (12 of 24) | 50% | 8 |
| **AI ops agent** | **100% (24 of 24)** | **100%** | **0** |

\*Retraining when the right move was fixing the data feed or rolling back.

Each diagnosis used 4 MCP tool calls, 1 LLM call and about 3 seconds. Full per-case output,
including the agent's written explanation, is in [`eval/results.json`](eval/results.json).

What this does and does not show: the decision rules are written into the agent's prompt, and
the monitor already computes signals such as "is the recall drop significant" and "is a newer
model than the reference live". So the evaluation measures whether the agent gathers the right
evidence, applies those rules reliably and explains its call with the actual numbers, which
the rule baseline cannot. Harder, mixed incidents (for example a data bug during a festival
sale) are not in the set yet.

## Results so far

- Production model (gradient boosting, threshold tuned for 90% precision on validation):
  PR-AUC 0.896, precision 0.888, recall 0.733 on a 50,000-transaction holdout.
- After a smurfing shift, the production model's recall on the new pattern falls to about 27%.
  Retraining with the recent labelled batch raises it to about 90%, while the old holdout stays
  as good (PR-AUC 0.896 → 0.899), so the gate promotes it.

## Run it locally

```bash
pip install -r requirements-dev.txt && pip install -e .
dvc repro                                   # simulate -> train (MLflow) -> gate
python -m fraudpilot.pipeline promote
uvicorn fraudpilot.serve.app:app --reload   # open http://localhost:8000
pytest -q
export GROQ_API_KEY=...                     # optional, for the agent
python eval/build_cases.py && python eval/run_eval.py --per-scenario 4
```

Or with Docker: `docker build -t fraudpilot . && docker run -p 8000:8000 -e GROQ_API_KEY=... fraudpilot`.

## Project layout

```
src/fraudpilot/simulate.py      PaySim-style transaction simulator with six incident scenarios
src/fraudpilot/model.py         features, gradient boosting model, threshold tuning, metrics
src/fraudpilot/pipeline.py      simulate / train (MLflow) / gate / promote steps used by DVC
src/fraudpilot/monitor.py       Evidently drift, data quality and performance checks
src/fraudpilot/agent/           MCP tool server, LangGraph agent, rule baseline
src/fraudpilot/serve/           FastAPI service, Prometheus metrics, live demo page
eval/                           agent evaluation cases and scorer
.github/workflows/              CI, Monitor, Heal, Agent evaluation
```

## Honest limits

- The data is simulated (PaySim-style mobile payment transactions), not real bank or UPI data. The
  simulator lets every incident have a known ground truth, which is what makes the agent measurable.
- In the demo, fraud labels arrive instantly. In real payments, confirmed fraud arrives days later
  through chargebacks, so monitoring would lean more on drift and data quality in the short term.
- The service runs on a single free instance; there is no streaming or horizontal scaling.
