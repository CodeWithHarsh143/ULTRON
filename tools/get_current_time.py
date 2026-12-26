from tools.base import BaseTool
from schemas.tool_schemas import CurrentTimeSchema, ToolResult
from datetime import datetime, timezone

TOOL_NAME = "current_time"
TOOL_DESCRIPTION = "fetches the current time"


class getCurrentTime(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name=TOOL_NAME,
            description=TOOL_DESCRIPTION,
            parameters_schema=CurrentTimeSchema.model_json_schema(),
        )

    async def execute(self, arguments: dict | None = None) -> ToolResult:
        return ToolResult(
            success=True, data=datetime.now(timezone.utc).strftime("%Y-%m-%d %H-%M-%S")
        )
