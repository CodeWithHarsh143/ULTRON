from openai import AsyncOpenAI
import asyncio
import json
from openai import APIError
from config import settings
from schemas.client_schemas import ToolCallRequest, CallResponse
from core.exceptions import LLMAPIError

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
