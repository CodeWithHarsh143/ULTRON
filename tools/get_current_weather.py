from pydantic import ValidationError
import time

from tools.base import BaseTool
import httpx
from schemas.tool_schemas import CurrentWeatherArgs
from schemas.tool_schemas import ToolResult

TOOL_NAME = "current_city_weather"
TOOL_DESCRIPTION = "get the current weather of the desired city"


class getCurrentWeather(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name=TOOL_NAME,
            description=TOOL_DESCRIPTION,
            parameters_schema=CurrentWeatherArgs.model_json_schema(),
        )

    async def execute(self, arguments: dict | None = None) -> ToolResult:
        args = CurrentWeatherArgs.model_validate(arguments)
        city: str = args.city
        url = f"https://wttr.in/{city}/format=3"

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(url)
                response.raise_for_status()
            return ToolResult(
                success=True,
                data=response.text,
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        except httpx.HTTPError as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_ms=(time.perf_counter() - start) * 1000,
            )
        except ValidationError as e:
            return ToolResult(
                success=False,
                error=f"Validation failed: {e.errors()}",
                duration_ms=(time.perf_counter() - start) * 1000,
            )
