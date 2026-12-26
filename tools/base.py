from abc import ABC, abstractmethod
from schemas.tool_schemas import ToolResult


class BaseTool(ABC):
    def __init__(self, name: str, description: str, parameters_schema: dict) -> None:
        self.name: str = name
        self.description: str = description
        self.parameters_schema: dict = parameters_schema

    @abstractmethod
    async def execute(self, arguments: dict | None = None) -> ToolResult:
        pass
