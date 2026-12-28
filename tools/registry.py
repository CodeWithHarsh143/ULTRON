from tools.base import BaseTool
from schemas.tool_schemas import ToolResult


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, BaseTool] = {}
        self.available = []

    def register(self, tool: BaseTool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"Tool {tool.name} is already register")
        self.tools[tool.name] = tool
        self.available.append(tool.name)

    def list_schemas(self) -> dict:
        schemas = {}
        for tool_name, tool in self.tools.items():
            # openai format
            schemas[tool_name] = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters_schema,
                },
            }
        return schemas

    def get(self, tool_name: str):
        if tool_name in self.tools:
            return self.tools[tool_name]

    async def execute(self, tool_name, arg: dict | str) -> ToolResult:
        if tool_name not in self.tools:
            return ToolResult(
                success=False,
                error=f"Unknown tool: {tool_name}. Available: {', '.join(self.available)}",
            )
        return await self.tools[tool_name].execute(arguments=arg)
