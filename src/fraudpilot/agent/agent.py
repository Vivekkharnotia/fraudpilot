"""AI ops agent: investigates a monitoring alert and recommends what to do.

The agent is a small LangGraph state graph on a Groq-hosted LLM:

    gather  ->  reason  ->  (drill-down tools  ->  reason)*  ->  submit diagnosis

* gather: always collects the core evidence through the FraudPilot MCP server (read-only tools),
  so no check is skipped.
* reason: the LLM reads the evidence and must call a tool: either a drill-down MCP tool
  (feature drift, per-type performance) or `submit_diagnosis` with its final answer.
* The diagnosis is structured (cause, action, confidence, summary, evidence). Any action it
  recommends (retrain, roll back, fix the data feed) still needs a human to approve it.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Cause = Literal["fraud_pattern_shift", "legitimate_seasonal_shift", "data_quality_issue",
                "bad_model_release", "none"]
Action = Literal["retrain", "fix_data_pipeline", "rollback", "monitor"]

CORE_TOOLS = ["get_monitoring_status", "get_data_quality", "get_model_performance", "get_deploy_history"]
DRILL_DOWN_TOOLS = ["get_feature_drift", "get_model_performance"]

SYSTEM_PROMPT = """You are the on-call ML engineer for FraudPilot, a payment fraud detection model.
A monitoring check has run and the core evidence has been collected for you. You may call
get_feature_drift or get_model_performance for more detail, then you MUST call submit_diagnosis
with the single most likely cause and the single best action.

Decide in this order and stop at the first rule that matches:
1. data_quality_issue -> fix_data_pipeline
   Data quality lists issues (for example balances suddenly zero, or sender balances no longer
   matching amounts). Retraining on broken data would make the model worse.
2. bad_model_release -> rollback
   Deploy history says live_model_released_after_reference is true (a newer version than the one
   the reference metrics came from is live) and performance dropped, while data quality is fine.
3. fraud_pattern_shift -> retrain
   live_model_released_after_reference is false, data quality is fine, and recall on labelled fraud
   dropped significantly (recall_drop_significant is true), usually concentrated in one transaction
   type. The model has not learned the new pattern.
4. legitimate_seasonal_shift -> monitor
   Input features drifted (for example amounts, balances or hours) but data quality is fine and
   recall did not drop significantly. Drift alone is not a reason to retrain.
5. none -> monitor
   No meaningful drift, no data issue and no significant performance drop.

A recent release time on the only model in the history is normal; it is only a bad release if a
newer version than the reference is live. In the summary, name the features, transaction types and
numbers that support your conclusion, in under 120 words."""


class Diagnosis(BaseModel):
    """Submit the final diagnosis. Call this exactly once, when you have decided."""
    cause: Cause = Field(description="Most likely root cause")
    action: Action = Field(description="Single recommended action for a human to approve")
    summary: str = Field(description="Required. Plain-English explanation with the key evidence and numbers")
    evidence: list[str] = Field(description="Required. Short bullet points of the evidence used")
    confidence: float = Field(ge=0, le=1, description="Required. Confidence in the diagnosis, 0 to 1")


SUBMIT = "submit_diagnosis"


class State(TypedDict):
    messages: Annotated[list, add_messages]
    trace: list
    diagnosis: dict | None
    steps: int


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

    return ChatGroq(model=model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
                    temperature=0, max_retries=2, timeout=60)


def _text(out) -> str:
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in out)
    return str(out)


def build_graph(llm, tools):
    """LangGraph state graph: gather -> reason <-> drill-down tools, ending at submit_diagnosis."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from langgraph.graph import END, START, StateGraph

    by_name = {t.name: t for t in tools}
    drill = [by_name[n] for n in DRILL_DOWN_TOOLS if n in by_name]
    submit_schema = convert_to_openai_tool(Diagnosis)
    submit_schema["function"]["name"] = SUBMIT
    model = llm.bind_tools([*drill, submit_schema], tool_choice="required")

    async def gather(state: State) -> dict:
        parts, trace = [], []
        for name in CORE_TOOLS:
            out = await by_name[name].ainvoke({})
            parts.append(f"### {name}\n{_text(out)}")
            trace.append({"tool": name, "args": {}})
        msg = HumanMessage("A monitoring check just finished. Core evidence collected with your tools:\n\n"
                           + "\n\n".join(parts) + "\n\nInvestigate further if needed, then call submit_diagnosis.")
        return {"messages": [msg], "trace": trace, "steps": 0}

    async def reason(state: State) -> dict:
        msgs = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        if state["steps"] >= 3:   # bound the loop: after three drill-downs the agent must decide
            msgs.append(HumanMessage("You have enough evidence. Call submit_diagnosis now."))
        reply = None
        for attempt in range(3):
            try:
                reply = await model.ainvoke(msgs)
                break
            except Exception as e:   # the provider rejects tool calls that do not match the schema
                if "tool_use_failed" not in str(e) or attempt == 2:
                    raise
                msgs = msgs + [HumanMessage(
                    "Your last tool call was rejected because it did not match the tool's schema "
                    f"({str(e)[:200]}). Call the tool again with every required field, including "
                    "cause, action, summary, evidence and confidence for submit_diagnosis.")]
        update = {"messages": [reply], "steps": state["steps"] + 1}
        for call in reply.tool_calls or []:
            if call["name"] == SUBMIT:
                update["diagnosis"] = Diagnosis(**call["args"]).model_dump()
        return update

    async def run_tools(state: State) -> dict:
        last: AIMessage = state["messages"][-1]
        out, trace = [], list(state["trace"])
        for call in last.tool_calls:
            if call["name"] in by_name:
                res = await by_name[call["name"]].ainvoke(call.get("args", {}))
                trace.append({"tool": call["name"], "args": call.get("args", {})})
                out.append(ToolMessage(content=_text(res), tool_call_id=call["id"], name=call["name"]))
            else:
                out.append(ToolMessage(content=f"Unknown tool {call['name']}", tool_call_id=call["id"]))
        return {"messages": out, "trace": trace}

    def route(state: State) -> str:
        if state.get("diagnosis"):
            return END
        if state["steps"] >= 5:
            return END
        return "tools" if state["messages"][-1].tool_calls else "reason"

    g = StateGraph(State)
    g.add_node("gather", gather)
    g.add_node("reason", reason)
    g.add_node("tools", run_tools)
    g.add_edge(START, "gather")
    g.add_edge("gather", "reason")
    g.add_conditional_edges("reason", route, {"tools": "tools", "reason": "reason", END: END})
    g.add_edge("tools", "reason")
    return g.compile()


async def diagnose_async(evidence_dir: str, llm=None) -> dict:
    """Run the agent against an evidence folder. Returns the diagnosis plus a tool-call trace."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    from langchain_mcp_adapters.tools import load_mcp_tools

    t0 = time.time()
    client = MultiServerMCPClient(_server_params(evidence_dir))
    try:
        # One MCP server process and session for the whole investigation.
        async with client.session("fraudpilot") as session:
            tools = await load_mcp_tools(session)
            graph = build_graph(llm or _llm(), tools)
            final = await graph.ainvoke({"messages": [], "trace": [], "diagnosis": None, "steps": 0},
                                        config={"recursion_limit": 20})
    except BaseExceptionGroup as eg:   # surface the real error instead of the task-group wrapper
        e = eg
        while isinstance(e, BaseExceptionGroup) and e.exceptions:
            e = e.exceptions[0]
        raise e from None
    if not final.get("diagnosis"):
        raise RuntimeError("agent did not submit a diagnosis")
    return {**final["diagnosis"], "tool_calls": final["trace"], "llm_calls": final["steps"],
            "seconds": round(time.time() - t0, 1)}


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
