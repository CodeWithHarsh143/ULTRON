from enum import Flag
from types import SimpleNamespace

from openai import AsyncOpenAI
import asyncio
import json
from openai import APIError
from config import settings
from schemas.client_schemas import ToolCallRequest, CallResponse
from core.exceptions import LLMAPIError
from collections.abc import AsyncIterator

client = AsyncOpenAI(base_url=settings.BASEURL, api_key=settings.API_KEY)


class LLMClient:
    def __init__(self, model: str = settings.MODEL) -> None:
        self.model = model

    async def call(
        self,
        messages: list[dict],
        tools: list[dict] | dict | None = None,
    ) -> CallResponse:
        if isinstance(tools, dict):
            tools = list(tools.values())

        if not tools:
            tools = None

        try:
            kwargs: dict = {
                "model": self.model,
                "messages": messages,
                "max_tokens": 300,
                "extra_body": {"thinking": False},
            }

            if tools is not None:
                kwargs["tools"] = tools

            response = await client.chat.completions.create(**kwargs)

            message = response.choices[0].message

            tool_calls: list[ToolCallRequest] = []

            for tool_call in message.tool_calls or []:
                try:
                    arguments = json.loads(tool_call.function.arguments)

                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "LLM returned invalid tool arguments "
                        f"for '{tool_call.function.name}'"
                    ) from exc

                if not isinstance(arguments, dict):
                    raise TypeError(
                        "Tool arguments must be a JSON object "
                        f"for '{tool_call.function.name}'"
                    )

                tool_calls.append(
                    ToolCallRequest(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        arguments=arguments,
                    )
                )

            return CallResponse(
                content=message.content,
                tool_calls=tool_calls,
            )

        except asyncio.CancelledError:
            raise

        except (APIError, ConnectionError, TimeoutError) as exc:
            raise LLMAPIError(f"API call failed: {exc}") from exc

    async def stream_call(
        self,
        messages: list[dict],
        tools: list[dict] | dict | None = None,
    ) -> AsyncIterator[CallResponse]:

        if isinstance(tools, dict):
            tools = list(tools.values())

        if not tools:
            tools = None
        full_answer: str = ""
        try:
            kwargs: dict = {
                "model": self.model,
                "messages": messages,
                "max_tokens": 500,
                "extra_body": {"thinking": False},
                "stream": True,
            }

            if tools is not None:
                kwargs["tools"] = tools
            stream = await client.chat.completions.create(**kwargs)
            tool_calls: dict[int, SimpleNamespace] = {}
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    token = delta.content
                    full_answer += token
                    yield CallResponse(content=token, tool_calls=[], stream_flag=True)

                for tc in delta.tool_calls or []:
                    obj = tool_calls.setdefault(
                        tc.index, SimpleNamespace(id="", name="", arguments="")
                    )

                    if tc.id:
                        obj.id = tc.id

                    if tc.function and tc.function.name:
                        obj.name += tc.function.name

                    if tc.function and tc.function.arguments:
                        obj.arguments += tc.function.arguments

            key_tool_calls: list[ToolCallRequest] = []

            for key in sorted(tool_calls):
                id: str = tool_calls[key].id
                name: str = tool_calls[key].name
                arguments: str = tool_calls[key].arguments
                try:
                    arg: dict = json.loads(arguments)

                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"LLM returned invalid tool arguments for '{name}'"
                    ) from exc

                if not isinstance(arg, dict):
                    raise TypeError(
                        f"Tool arguments must be a JSON object for '{name}'"
                    )
                key_tool_calls.append(ToolCallRequest(id=id, name=name, arguments=arg))

            yield CallResponse(
                content=full_answer, tool_calls=key_tool_calls, stream_flag=False
            )
        except asyncio.CancelledError:
            # Client disconnected (stop button / navigation). The DB session is being
            # torn down at this point, so don't attempt any writes — just stop
            # generation and let the cancellation propagate cleanly. The partial
            # answer is already visible in the client UI.
            raise

        except (APIError, ConnectionError, TimeoutError) as exc:
            raise LLMAPIError(f"API call failed: {exc}") from exc

        except KeyboardInterrupt:
            tool_calls = {}
            raise

        except Exception:
            raise
