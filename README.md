# FraudPilot

**Payment fraud detection that heals itself: an MLOps pipeline with an AI ops agent.**

Built by **[Vivek Kharnotia](https://vivekkharnotia.github.io)** · [LinkedIn](https://www.linkedin.com/in/vivek-kharnotia-ba0171283) · [GitHub](https://github.com/Vivekkharnotia)

Fraud models get worse silently. Fraudsters change tactics, upstream data feeds break, and a bad
release can slip through. FraudPilot watches its own model. When something goes wrong, an AI agent
reads the evidence, works out *why*, and recommends the fix: retrain, roll back, fix the data feed,
or do nothing. A person approves, the pipeline carries it out, and a new model only reaches
production if it beats the current one.

**[Live demo](https://fraudpilot.onrender.com)** (free instance, so the first visit can take a minute to wake up)

![FraudPilot live demo: send payments, run the monitoring check, ask the agent](docs/demo.gif)

**Stack:** Python, scikit-learn, MLflow, DVC, FastAPI, Docker, GitHub Actions, Evidently, Prometheus,
Grafana, Kubernetes, LangGraph, MCP, Groq, Render

## The self-healing loop

```mermaid
flowchart LR
    T[Payment traffic] --> API[FastAPI model service]
    API --> M[Monitor<br/>Evidently drift + data quality + recall/precision]
    M -- alert --> A[AI ops agent<br/>LangGraph + MCP tools]
    A --> I[GitHub issue<br/>diagnosis + plan]
    I -- person adds 'approved' --> H[Heal workflow]
    H -- retrain --> P[DVC pipeline<br/>train -> MLflow -> gate]
    P -- passes gate --> D[Promote + redeploy]
    H -- rollback --> D
    D --> API
```

1. **Serve.** A FastAPI service scores payments (`POST /predict`) and exposes Prometheus metrics (`GET /metrics`).
2. **Monitor.** The monitor compares a window of recent traffic with the training reference:
   Evidently drift per feature, data quality checks (zero or inconsistent balances, missing values),
   and recall and precision on recently confirmed fraud. A performance alert needs a drop larger
   than 15 points *and* 2.5 standard errors, so small windows do not cause false alarms.
3. **Diagnose.** On an alert, the agent (a LangGraph state graph: gather → reason → drill down →
   submit) investigates through a read-only MCP tool server (`get_monitoring_status`,
   `get_feature_drift`, `get_data_quality`, `get_model_performance`, `get_deploy_history`) and
   returns a structured diagnosis: cause, action, confidence and evidence. It cannot change anything.
4. **Approve.** The Monitor workflow opens a GitHub issue with the diagnosis. Adding the `approved`
   label starts the Heal workflow.
5. **Heal.** For `retrain`, the labelled batch is recorded in `feedback.yaml`, `dvc repro` rebuilds
   the data and trains a candidate (every run tracked in MLflow), and the promotion gate compares
   candidate and production on the same old and recent evaluation sets. The candidate ships only if
   it is at least as good on recent data and within 0.5 PR-AUC points on the old holdout. The
   workflow commits it and triggers a Render redeploy. For `rollback`, the last good version is
   restored from git history.

## It ran for real

Both repair paths have run end to end on this repository:

- **Retrain ([issue #1](https://github.com/Vivekkharnotia/fraudpilot/issues/1)).** Fraudsters switched to
  small, rapid cash-outs. The monitor saw recall fall 47 points, the agent diagnosed a fraud pattern
  shift concentrated in CASH_OUT, and after approval the pipeline retrained and promoted a new model:

  | Evaluation set | Model | PR-AUC | Precision | Recall |
  |---|---|---|---|---|
  | New fraud pattern | before | 0.353 | 0.845 | 0.249 |
  | New fraud pattern | after | **0.969** | **0.949** | **0.877** |
  | Original holdout | before | 0.896 | 0.888 | 0.733 |
  | Original holdout | after | 0.895 | 0.873 | 0.735 |

  The first attempt was blocked by the gate over a 0.001 PR-AUC difference on the old holdout, which
  is noise; the gate now allows 0.5 points there.
- **Rollback ([issue #2](https://github.com/Vivekkharnotia/fraudpilot/issues/2)).** A faulty hotfix model
  went live. The agent saw that the live version was newer than the reference while inputs were
  clean, recommended a rollback, and after approval the service was redeployed with the last good model.

## Why an agent and not a rule?

The usual rule is "retrain when drift is detected". That is wrong in common cases: retraining on a
broken data feed teaches the model garbage, retraining after a bad release hides the real problem,
and a festival sale causes drift without making the model worse.

The agent is scored on simulated incidents with known causes (`eval/`). The evaluation trains its
own fixed baseline model, so its cases do not change when production is retrained.

| Situation | What changes | Correct action |
|---|---|---|
| Normal day | nothing | monitor |
| Small rapid cash-outs | fraud moves to many small withdrawals | retrain |
| Fake merchants | fraud appears in PAYMENT transactions | retrain |
| Festival sale | genuine amounts and evening activity rise | monitor |
| Balance bug | upstream feed sends zero balances | fix data pipeline |
| Bad release | a faulty model version goes live | rollback |
| Mixed: festival + balance bug | genuine drift hides a data bug | fix data pipeline |
| Mixed: festival + cash-out fraud | genuine drift hides a fraud shift | retrain |
| Mixed: festival + bad release | genuine drift hides a bad release | rollback |

Latest complete run (all 45 incidents, 6 per situation including the 9 mixed ones, `openai/gpt-oss-20b` on Groq):

| Method | Correct action | Correct cause | Harmful retrains* |
|---|---|---|---|
| Rule baseline (retrain on any alert) | 49% (22 of 45) | 47% | 18 |
| **AI ops agent** | **100% (45 of 45)** | **100%** | **0** |

\*Retraining when the right move was fixing the data feed or rolling back.

Earlier runs on 27 and 24 incidents also scored 27 of 27 and 24 of 24. Each diagnosis used 4 MCP
tool calls and 1 LLM call: under 3 seconds in CI and about 12 seconds on the free live instance.
Every run's per-case output, including the agent's written explanation, is attached to its Agent
evaluation workflow run and saved to [`eval/results.json`](eval/results.json). The free Groq plan
allows about 100 requests a day, so a run that hits the cap waits and resumes rather than recording
errors.

What this does and does not show: the decision rules are written into the agent's prompt, and the
monitor already computes signals such as "is the recall drop significant" and "is a newer model than
the reference live". A plain-code cascade of the same rules (`paper/rule_baselines.py`) is also
correct on all 45 incidents, and removing any one rule or reordering them costs 6 to 9 incidents. So
the gain over "retrain on every alert" comes from checking the evidence in the right order; the agent
adds a written explanation with the actual numbers, which a rule cannot, and a place to handle cases
the rules do not cover.

## The live demo

| What the monitor sees | What the agent says |
|---|---|
| ![Monitor readout](docs/demo-monitor.png) | ![Agent diagnosis](docs/demo-agent.png) |

Pick a situation, send 2,500 simulated payments, run the monitoring check, then ask the agent. A 3D
view shows every account as a bar: payments light it up and fraud spikes it red. The page shows recall
by payment type against the release, the reasons behind each flag, the agent's tool calls and verdict,
and every model release. The [API page](https://fraudpilot.onrender.com/docs) lets you score a payment
live and see the reasons.

![API page with a live request](docs/demo-api.png)

## How good is the model?

On 100,000 fresh simulated payments (1,228 of them fraud), the live model reaches **0.997 ROC-AUC,
0.89 PR-AUC, 89% precision and 74% recall** (99.6% accuracy). Accuracy alone says little here: a
model that never flags anything scores 98.8%, because fraud is rare.

Every model family below got a comparable tuning budget (a small grid, chosen on the validation set
only), the same features and data, and its threshold set by the same rule (90% precision on
validation); all are compared on one unseen test set (`eval/compare_models.py`). They are trained on
the original training data only, so the FraudPilot row differs slightly from the live model, which was
also retrained on the approved smurfing batch:

| Model | Settings tried | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train time |
|---|---|---|---|---|---|---|---|---|
| Always say "not fraud" | – | 98.77% | 0% | 0% | 0.00 | 0.500 | 0.012 | – |
| Logistic regression | 6 | 98.97% | 89% | 18% | 0.30 | 0.987 | 0.643 | 0.4s |
| Decision tree | 12 | 99.02% | 90% | 23% | 0.37 | 0.973 | 0.714 | 1.4s |
| Random forest | 8 | 99.43% | 89% | 61% | 0.73 | 0.992 | 0.840 | 64.8s |
| XGBoost | 24 | 99.56% | 90% | 72% | 0.80 | 0.997 | 0.891 | 10.7s |
| LightGBM | 24 | 99.56% | 91% | 72% | 0.80 | 0.997 | 0.893 | 4.2s |
| FraudPilot, first release | 1 | 99.52% | 88% | 71% | 0.78 | 0.997 | 0.876 | 1.4s |
| **FraudPilot (HistGradientBoosting, tuned)** | 24 | **99.57%** | **91%** | **72%** | **0.80** | **0.997** | **0.893** | 4.4s |

Tuning (smaller trees with 15 leaves, stronger L2 regularisation, at least 80 payments per leaf and
more boosting rounds) lifted PR-AUC from 0.877 to 0.894 on average over three fresh test sets, with
precision up from 87% to 90% and recall from 72% to 73% at the operating threshold; the recall
reachable at exactly 90% precision rose from 67% to 74% (`paper/results/classifier.json`). After
equal tuning the three boosted models are within noise of each other. FraudPilot uses scikit-learn's
HistGradientBoosting because it handles the payment type natively, needs no extra dependency and
keeps the free 512 MB server within memory. The linear model and a single tree reach the precision
target only by missing most fraud. Some fraud is deliberately made indistinguishable from genuine
payments in the simulator, so no model reaches 100% recall.

## Why was this payment flagged?

Every flag comes with reason codes, the way a bank explains a declined payment, for example
"Moves 98% of the sender's balance", "Sent from a device never seen on this account" or "Made at
02:00, a high-risk hour". `POST /predict` returns them, and the live demo shows them under each
flagged payment plus a summary of why payments were flagged in the batch.

They come from tree path attribution (the Saabas method) on the gradient boosting model: each
split a payment passes credits its feature with the change in log-odds, and the credits add up
exactly to the model's score. It needs no extra libraries, which keeps the service inside the free
server's 512 MB (SHAP alone added about 60 MB there). Checked against SHAP TreeExplainer on 473
flagged payments across all scenarios (`eval/explain_agreement.py`, run in CI):

| Check | Result |
|---|---|
| Top reason is the same as SHAP's top reason | 95.1% |
| Top reason is in SHAP's top three | 96.2% |

## Grafana monitoring

`monitoring/` runs the API, Prometheus and a provisioned Grafana dashboard with Docker Compose:

```bash
docker compose -f monitoring/docker-compose.yml up -d --build
# API :8000   Prometheus :9090   Grafana :3000 (dashboard "FraudPilot")
```

The dashboard has eight panels: the monitoring alert, share of features drifted, recall on recent
labelled fraud, payments scored, scored and flagged payments per second, share of payments flagged,
scoring latency (p50 and p95), and drift and recall over time.

The Monitoring stack workflow starts this stack on GitHub Actions, sends traffic through several
incidents, and checks that Prometheus is scraping the API, Grafana serves the dashboard, and every
panel's query returns data through Grafana's Prometheus data source.

## Kubernetes

`k8s/` deploys the API with a rolling update that never removes a serving pod before its
replacement is ready, startup/readiness/liveness probes, resource limits, a short shutdown delay so
in-flight requests finish, and an autoscaler (1 to 4 pods at 60% CPU). The **Kubernetes** workflow
proves it on every change: it builds the image, deploys to a kind cluster, scores a payment through
the Service, replaces every pod while probing from inside the cluster, then sends load.

| Check (GitHub Actions, kind cluster) | Result |
|---|---|
| Requests failed during a rolling update | 0 of 148 |
| Pods under load | scaled from 1 to 4 |

```bash
kubectl apply -k k8s/
```

## Run it locally

```bash
pip install -r requirements-dev.txt && pip install -e .
dvc repro                                   # simulate -> train (MLflow) -> gate
python -m fraudpilot.pipeline promote
uvicorn fraudpilot.serve.app:app --reload   # open http://localhost:8000
pytest -q
export GROQ_API_KEY=...                     # optional, for the agent
python eval/build_cases.py && python eval/run_eval.py --per-scenario 3
```

## Project layout

```
src/fraudpilot/simulate.py      PaySim-style payment simulator with incident scenarios (combinable with +)
src/fraudpilot/model.py         features, gradient boosting model, threshold tuning, metrics
src/fraudpilot/pipeline.py      simulate / train (MLflow) / gate / promote steps used by DVC
src/fraudpilot/monitor.py       Evidently drift, data quality and performance checks
src/fraudpilot/agent/           MCP tool server, LangGraph agent, rule baseline
src/fraudpilot/explain.py       reason codes for each fraud flag (tree path attribution)
src/fraudpilot/serve/           FastAPI service, Prometheus metrics, live demo page
k8s/                            Kubernetes deployment, service and autoscaler
monitoring/                     Prometheus + Grafana stack (docker compose)
eval/                           agent evaluation cases and scorer
.github/workflows/              CI, Monitor, Heal, Agent evaluation, Monitoring stack, Kubernetes
```

## Honest limits

- The data is simulated (PaySim-style mobile payments), not real bank or UPI data. The simulator gives
  every incident a known ground truth, which is what makes the agent measurable.
- In the demo, fraud labels arrive instantly. In real payments, confirmed fraud arrives days later
  through chargebacks, so monitoring would lean more on drift and data quality in the short term.
- The "bad release" is simulated in the monitor and the demo; the faulty model is never committed.
- The live demo runs on one free instance. Scaling is shown on Kubernetes in CI, not in production,
  and there is no streaming (Kafka) ingestion.

## Author

**Vivek Kharnotia**, M.Tech in AI/ML, Lovely Professional University.
[Portfolio](https://vivekkharnotia.github.io) · [LinkedIn](https://www.linkedin.com/in/vivek-kharnotia-ba0171283) · [GitHub](https://github.com/Vivekkharnotia)

## License

[MIT](LICENSE) © 2026 Vivek Kharnotia. You may reuse the code; keep the copyright notice.
