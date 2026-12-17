"""A scripted chat model so the agent graph can be tested without an API key."""
from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DRILL = ["get_feature_drift"]   # one drill-down call; the four core tools are always gathered first


class ScriptedModel(BaseChatModel):
    """Makes one drill-down tool call, then submits a fixed diagnosis."""
    answer: dict
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kw: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        self.step += 1
        if self.step <= len(DRILL):
            call = {"name": DRILL[self.step - 1], "args": {}, "id": f"call_{self.step}"}
        else:
            call = {"name": "submit_diagnosis", "args": self.answer, "id": "submit"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])


class RejectOnceModel(ScriptedModel):
    """First call fails the way Groq does for a schema mismatch, then behaves like ScriptedModel."""
    rejected: bool = False

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        if not self.rejected:
            self.rejected = True
            raise ValueError("Error code: 400 - tool_use_failed: missing properties: 'summary'")
        return super()._generate(messages, stop, run_manager, **kw)
