from collections.abc import Sequence
from typing import Any

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable


class ToolCallingFake(GenericFakeChatModel):
    """Replays scripted messages; tool calls included. Never touches the network."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, Any]:
        return self


class BrokenModel(ToolCallingFake):
    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{n}"}])
        for n, (name, args) in enumerate(calls)
    ]


def scripted(*calls: tuple[str, dict[str, Any]]) -> BaseChatModel:
    return ToolCallingFake(messages=iter(tool_calls(*calls)))
