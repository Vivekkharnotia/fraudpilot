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
A monitoring check has run and the core evidence (monitoring status, data quality, model performance
and deploy history) has already been collected for you below. Use get_feature_drift or
get_model_performance for more detail if you need it, then give the single most likely cause and
the single best action.

Decide in this order and stop at the first rule that matches:
1. data_quality_issue -> fix_data_pipeline
   Data quality lists issues (for example balances suddenly zero, or sender balances no longer
   matching amounts). Retraining on broken data would make the model worse.
2. bad_model_release -> rollback
   Deploy history says live_model_released_after_reference is true (a newer version than the one
   the reference metrics came from is live), and performance dropped while data quality is fine.
3. fraud_pattern_shift -> retrain
   The live model is the reference model (live_model_released_after_reference is false), data
   quality is fine, and recall on labelled fraud dropped significantly (recall_drop_significant is
   true), usually concentrated in one transaction type. The model has not learned the new pattern.
4. legitimate_seasonal_shift -> monitor
   Input features drifted (for example amounts, balances or hours) but data quality is fine and
   recall did not drop significantly. Drift alone is not a reason to retrain.
5. none -> monitor
   No meaningful drift, data issue or significant performance drop.

A recent release time on the only model in the history is normal; it is not a bad release unless
a newer version than the reference is live. Be specific in the summary: name the features,
transaction types and numbers that support your conclusion. Keep the summary under 120 words."""

CORE_TOOLS = ["get_monitoring_status", "get_data_quality", "get_model_performance", "get_deploy_history"]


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

    from langchain_core.messages import HumanMessage

    client = MultiServerMCPClient(_server_params(evidence_dir))
    t0 = time.time()
    async with client.session("fraudpilot") as session:
        from langchain_mcp_adapters.tools import load_mcp_tools

        tools = await load_mcp_tools(session)
        by_name = {t.name: t for t in tools}
        # Step 1: always gather the core evidence through the MCP tools, so no check is skipped.
        evidence = []
        for name in CORE_TOOLS:
            out = await by_name[name].ainvoke({})
            evidence.append(f"### {name}\n{_text(out)}")
        messages = [HumanMessage(
            "A monitoring check just finished. Here is the core evidence, collected with your tools:\n\n"
            + "\n\n".join(evidence)
            + "\n\nInvestigate further with your tools if needed, then give your diagnosis.")]
        # Step 2: the LLM reasons over the evidence, drills down with more tool calls if it wants,
        # and returns a structured diagnosis.
        agent = create_react_agent(llm or _llm(), tools, prompt=SYSTEM_PROMPT, response_format=Diagnosis)
        result = await agent.ainvoke({"messages": messages}, config={"recursion_limit": max_steps})
    trace = [{"tool": n, "args": {}} for n in CORE_TOOLS]
    for m in result["messages"]:
        for call in getattr(m, "tool_calls", None) or []:
            trace.append({"tool": call["name"], "args": call.get("args", {})})
    diag: Diagnosis = result["structured_response"]
    return {**diag.model_dump(), "tool_calls": trace, "seconds": round(time.time() - t0, 1)}


def _text(out) -> str:
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in out)
    return str(out)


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
