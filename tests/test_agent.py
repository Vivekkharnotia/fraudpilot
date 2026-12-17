import asyncio
import json


from fakes import DRILL, ScriptedModel
from fraudpilot.agent.agent import diagnose_async


def _evidence(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"alert": True, "drifted_features": ["oldbalance_orig"],
                                                      "data_quality_issues": ["oldbalance_orig is zero in 80% of rows"],
                                                      "recall_drop": 0.0, "precision_drop": 0.8}))
    (tmp_path / "data_quality.json").write_text(json.dumps({"issues": ["oldbalance_orig is zero in 80% of rows"]}))
    (tmp_path / "performance.json").write_text(json.dumps({"current": {"recall": 0.9}, "by_type": {}}))
    (tmp_path / "deploy_history.json").write_text(json.dumps([{"version": "v1"}]))
    return tmp_path


def test_agent_calls_mcp_tools_and_returns_structured_diagnosis(tmp_path):
    answer = {"cause": "data_quality_issue", "action": "fix_data_pipeline", "confidence": 0.9,
              "summary": "Balances are zero.", "evidence": ["80% zero balances"]}
    d = asyncio.run(diagnose_async(str(_evidence(tmp_path)), llm=ScriptedModel(answer=answer)))
    assert d["action"] == "fix_data_pipeline"
    from fraudpilot.agent.agent import CORE_TOOLS

    assert [t["tool"] for t in d["tool_calls"]] == CORE_TOOLS + DRILL
    assert d["llm_calls"] == 2


def test_mcp_tools_read_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUDPILOT_EVIDENCE", str(_evidence(tmp_path)))
    from fraudpilot.agent import mcp_server

    assert json.loads(mcp_server.get_monitoring_status())["alert"] is True
    assert "Unknown feature" in mcp_server.get_feature_drift("nope") or "No drift" in mcp_server.get_feature_drift("nope")


def test_agent_retries_when_provider_rejects_a_tool_call(tmp_path):
    from fakes import RejectOnceModel

    answer = {"cause": "none", "action": "monitor", "confidence": 0.8, "summary": "Normal.", "evidence": ["ok"]}
    d = asyncio.run(diagnose_async(str(_evidence(tmp_path)), llm=RejectOnceModel(answer=answer)))
    assert d["action"] == "monitor"
