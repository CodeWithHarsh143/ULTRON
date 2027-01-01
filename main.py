import asyncio
import aioconsole
import json
from core.exceptions import LLMAPIError
from core.prompts import SYSTEM_PROMPT, _friendly_upstream_error
from llm.client import LLMClient
from schemas.client import ToolCallRequest
from schemas.tool import ToolResult
from tools.get_current_time import getCurrentTime
from tools.get_current_weather import getCurrentWeather
from tools.registry import ToolRegistry
from utils.console import *
from config import settings
from tools.search_knowledge_base import searchKnowledgeBase


MAX_STEPS = settings.MAX_STEPS

try:
    registry = ToolRegistry()
    registry.register(getCurrentTime())
    registry.register(getCurrentWeather())
    registry.register(searchKnowledgeBase())
except ValueError as e:
    error(f"Registry error: {e}")
    raise

llm = LLMClient()


def assistant_formatted_tool_call(tool_calls: list[ToolCallRequest]) -> list[dict]:
    formatted_calls = []
    for tc in tool_calls:
        entry: dict = {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.name,
                "arguments": json.dumps(tc.arguments),
            },
        }
        formatted_calls.append(entry)
    return formatted_calls


async def loop():

    messages = []
    messages.append(
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    )
    while True:
        try:
            prompt = await aioconsole.ainput("✨Chat: ")
            if prompt.lower() in ["/exit", "/quit", "/bye"]:
                break
            if prompt.lower() == "/clear":
                messages = []

                messages.append(
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    }
                )
                continue
            if prompt.lower() == "/help":
                pass
            if prompt.lower() == "":
                continue
            messages.append({"role": "user", "content": prompt})

            print("🤖 Assistant: ", end="", flush=True)
            # chainned tool calling
            final_answer: str = ""
            try:
                for loop_step in range(MAX_STEPS):
                    tool_call_len: int = 0
                    async for response in llm.stream_call(
                        messages=messages, tools=registry.list_schemas()
                    ):
                        if response.stream_flag:
                            print(response.content, end="", flush=True)
                            continue
                        final_answer = response.content
                        if final_answer == "":
                            warning("llm final answer is empty")
                        tool_call_len = len(response.tool_calls)
                        if tool_call_len == 0:
                            log(f"No tools calls in {loop_step + 1} step")
                            break
                        step(
                            f"Step {loop_step + 1}: model requested {len(response.tool_calls)} tool calls"
                        )
                        messages.append(
                            {
                                "role": "assistant",
                                "content": response.content,
                                "tool_calls": assistant_formatted_tool_call(
                                    response.tool_calls
                                ),
                            }
                        )
                        for tool in response.tool_calls or []:
                            info(f"🔧 {tool}")
                            result: ToolResult = await registry.execute(
                                tool_name=tool.name, arg=tool.arguments
                            )

                            if result.success:
                                success(f"{result.data}")
                            else:
                                error(f"{result.error}")

                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool.id,
                                    "name": tool.name,
                                    "content": result.model_dump_json(),  # converting ToolResult pydentic schema to json schema
                                }
                            )

                    if tool_call_len == 0:
                        break
                else:  # call if no break happen
                    final_answer = (
                        "Sorry, I could not finish this within the step limit"
                    )
            except asyncio.CancelledError:
                print("\n {Stopped by you}\n")
                continue
            messages.append({"role": "assistant", "content": final_answer})
            print("\n")  # for new line

        except LLMAPIError:
            print("Sorry, the AI service is temporarily unavailable. Please try again.")
            error("LLM API error")
            return

        except Exception as e:
            print(_friendly_upstream_error(e))
            error(str(e))
            return


if __name__ == "__main__":
    try:
        asyncio.run(loop())
    except KeyboardInterrupt:
        print("\nexit")
