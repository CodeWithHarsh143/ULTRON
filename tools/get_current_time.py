from tools.base import BaseTool
from schemas.tool_schemas import CurrentTimeSchema, ToolResult
from datetime import datetime
from zoneinfo import ZoneInfo

TOOL_NAME = "current_time"
TOOL_DESCRIPTION = "Retrieves the current date and time based on the system's local timezone. Can return the current date only, current time only, or both date and time together. Use this tool whenever you need accurate real-time temporal information instead of relying on the model's internal knowledge. The response should include the timezone and UTC offset to avoid ambiguity."


class getCurrentTime(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name=TOOL_NAME,
            description=TOOL_DESCRIPTION,
            parameters_schema=CurrentTimeSchema.model_json_schema(),
        )

    async def execute(self, arguments: dict | None = None) -> ToolResult:
        current_time = datetime.now(ZoneInfo("Asia/Kolkata")).strftime(
            "%Y-%m-%d %I:%M %p"
        )
        return ToolResult(success=True, data=current_time)
