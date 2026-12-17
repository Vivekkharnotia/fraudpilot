"""A scripted chat model so the agent loop can be tested without an API key."""
from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

TOOLS = ["get_feature_drift"]   # extra drill-down call; the four core tools are always gathered first


class ScriptedModel(BaseChatModel):
    """Calls each investigation tool once, then answers with a fixed diagnosis."""
    answer: dict
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kw: Any) -> "ScriptedModel":
        return self

    def with_structured_output(self, schema: Any, **kw: Any):
        return RunnableLambda(lambda _: schema(**self.answer))

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        if self.step < len(TOOLS):
            name = TOOLS[self.step]
            self.step += 1
            msg = AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": f"call_{self.step}"}])
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])
