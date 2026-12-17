"""AI ops agent: investigates a monitoring alert and recommends what to do.

The agent is a LangGraph ReAct loop on a Groq-hosted LLM. Its only tools come from the
FraudPilot MCP server, which exposes read-only monitoring evidence. It returns a structured
diagnosis; any action it recommends (retrain, rollback, fix the data feed) needs a human
to approve it.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Literal

from pydantic import BaseModel, Field

Cause = Literal["fraud_pattern_shift", "legitimate_seasonal_shift", "data_quality_issue",
                "bad_model_release", "none"]
Action = Literal["retrain", "fix_data_pipeline", "rollback", "monitor"]

SYSTEM_PROMPT = """You are the on-call ML engineer for FraudPilot, a payment fraud detection model.
A monitoring check has run. Investigate with your tools, then decide the most likely cause and the
single best action. Always check the monitoring status, data quality, model performance and deploy
history before deciding.

How to reason:
- data_quality_issue -> fix_data_pipeline: inputs are broken (for example balances suddenly zero, or
  balances no longer match amounts). Retraining on broken data would make things worse.
- fraud_pattern_shift -> retrain: data quality is fine but recall on labelled fraud has dropped,
  usually concentrated in one transaction type or behaviour the model has not learned.
- legitimate_seasonal_shift -> monitor: inputs drifted (for example amounts or hours changed) but
  data quality is fine and recall and precision are close to the release values. Drift alone is
  not a reason to retrain.
- bad_model_release -> rollback: inputs and data quality are stable but performance dropped right
  after a new model version was released.
- none -> monitor: no meaningful drift, data issue or performance drop.

Be specific in the summary: name the features, transaction types and numbers that support your
conclusion. Keep the summary under 120 words."""


class Diagnosis(BaseModel):
    cause: Cause = Field(description="Most likely root cause")
    action: Action = Field(description="Single recommended action for a human to approve")
    confidence: float = Field(ge=0, le=1, description="Confidence in the diagnosis, 0 to 1")
    summary: str = Field(description="Plain-English explanation with the key evidence and numbers")
    evidence: list[str] = Field(description="Short bullet points of the evidence used")


def _server_params(evidence_dir: str) -> dict:
    return {
        "fraudpilot": {
            "command": sys.executable,
            "args": ["-m", "fraudpilot.agent.mcp_server"],
            "transport": "stdio",
            "env": {**os.environ, "FRAUDPILOT_EVIDENCE": evidence_dir},
        }
    }


def _llm(model: str | None = None):
    from langchain_groq import ChatGroq

    return ChatGroq(model=model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
                    temperature=0, max_retries=2, timeout=60)


async def diagnose_async(evidence_dir: str, llm=None, max_steps: int = 14) -> dict:
    """Run the agent against an evidence folder. Returns the diagnosis plus a tool-call trace."""
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent

    client = MultiServerMCPClient(_server_params(evidence_dir))
    tools = await client.get_tools()
    agent = create_react_agent(llm or _llm(), tools, prompt=SYSTEM_PROMPT, response_format=Diagnosis)
    t0 = time.time()
    result = await agent.ainvoke(
        {"messages": [("user", "A monitoring check just finished. Investigate and give your diagnosis.")]},
        config={"recursion_limit": max_steps},
    )
    trace = []
    for m in result["messages"]:
        for call in getattr(m, "tool_calls", None) or []:
            trace.append({"tool": call["name"], "args": call.get("args", {})})
    diag: Diagnosis = result["structured_response"]
    return {**diag.model_dump(), "tool_calls": trace, "seconds": round(time.time() - t0, 1)}


def diagnose(evidence_dir: str = "runtime/evidence", llm=None) -> dict:
    return asyncio.run(diagnose_async(evidence_dir, llm=llm))


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Run the FraudPilot ops agent on an evidence folder")
    p.add_argument("--evidence", default="runtime/evidence")
    p.add_argument("--out", default="")
    a = p.parse_args()
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set")
    d = diagnose(a.evidence)
    txt = json.dumps(d, indent=2)
    print(txt)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
