import asyncio
import json

from llm.client import LLMClient
from schemas.client_schemas import CallResponse, ToolCallRequest
from schemas.tool_schemas import ToolResult
from tools.get_current_time import getCurrentTime
from tools.registry import ToolRegistry
from tools.get_current_weather import getCurrentWeather
from Utilities.utilities import log


MAX_STEPS = 10

registry = ToolRegistry()
registry.register(getCurrentTime())
registry.register(getCurrentWeather())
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
            "content": "Act like a very humble agent and response under 100 words",
        }
    )
    while True:
        try:
            prompt: str = input("✨Chat: ")
            if prompt.lower() in ["/exit", "/quit", "/bye"]:
                break
            messages.append({"role": "user", "content": prompt})
            # chainned tool calling
            final_answer: str = ""
            for step in range(MAX_STEPS):
                response: CallResponse = await llm.call(
                    messages=messages, tools=registry.list_schemas()
                )

                if len(response.tool_calls) == 0:
                    final_answer = response.content
                    break
                log(
                    f"Step {step + 1}: model requested {len(response.tool_calls)} tool calls"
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
                    log(f"🔧 {tool}")
                    result: ToolResult = await registry.execute(
                        tool_name=tool.name, arg=tool.arguments
                    )

                    if result.success:
                        log(f"  ↪️ {result.data}")
                    else:
                        log(f"  ↪️ Error: {result.error}")

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool.id,
                            "name": tool.name,
                            "content": result.model_dump_json(),  # converting ToolResult pydentic schema to json schema
                        }
                    )

            else:  # call if no break happen
                final_answer = "Sorry, I could not finish this within the step limit"

            print("🤖 Assistant: ", final_answer)
            messages.append({"role": "assistant", "content": final_answer})

        except KeyboardInterrupt:
            print("\nexit")
            break


if __name__ == "__main__":
    asyncio.run(loop())
