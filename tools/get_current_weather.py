from pydantic import ValidationError
import time
import asyncio
from tools.base import BaseTool
import httpx
from utils.console import api, error, log
from schemas.tool import CurrentWeatherArgs, ToolResult

TOOL_NAME = "current_city_weather"
TOOL_DESCRIPTION = "Get the current weather of the desired city"

RETRY_STATUS_CODES = {429, 502, 503, 504}


class getCurrentWeather(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name=TOOL_NAME,
            description=TOOL_DESCRIPTION,
            parameters_schema=CurrentWeatherArgs.model_json_schema(),
        )

    async def execute(self, arguments: dict | None = None) -> ToolResult:

        start = time.perf_counter()

        def duration():
            return (time.perf_counter() - start) * 1000

        try:
            # Validate arguments first
            args = CurrentWeatherArgs.model_validate(arguments or {})
            city = args.city

            async with httpx.AsyncClient(timeout=15.0) as client:
                # Step 1: Get city coordinates

                geo_url = "https://geocoding-api.open-meteo.com/v1/search"
                api(geo_url)
                geo_response = await client.get(
                    geo_url, params={"name": city, "count": 1}
                )

                geo_response.raise_for_status()

                location = geo_response.json()

                if not location.get("results"):
                    return ToolResult(
                        success=False,
                        error=f"City '{city}' not found",
                        duration_ms=duration(),
                    )

                latitude = location["results"][0]["latitude"]
                longitude = location["results"][0]["longitude"]

                # Step 2: Get current weather
                weather_url = "https://api.open-meteo.com/v1/forecast"
                api(weather_url)
                weather_params = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": ("temperature_2m,relative_humidity_2m,wind_speed_10m"),
                }

                # Step 3: Retry mechanism
                response = None

                for attempt in range(3):
                    response = await client.get(weather_url, params=weather_params)

                    if response.status_code not in RETRY_STATUS_CODES:
                        error("weather api is not working")
                        break

                    if attempt == 2:
                        log("all weather api retrys are done: None give correct result")
                        response.raise_for_status()

                    retry_after = response.headers.get(
                        "Retry-After"
                    )  # server returns how much to wait before retry

                    try:
                        delay = (
                            float(retry_after) if retry_after else 2**attempt
                        )  # if retry_after exits then delay is retry_after else exponential backoff
                    except ValueError:
                        delay = 2**attempt

                    await asyncio.sleep(min(delay, 30))  # sleep till trying next call

                if not response:
                    return ToolResult(success=False, error="Api does not give data")

                response.raise_for_status()

                # Step 4: Extract weather data
                data = response.json()
                current = data["current"]

                weather_info = {
                    "city": city,
                    "temperature": current["temperature_2m"],
                    "humidity": current["relative_humidity_2m"],
                    "wind_speed": current["wind_speed_10m"],
                }

                return ToolResult(
                    success=True,
                    data=weather_info,
                    duration_ms=duration(),
                )

        except ValidationError as e:
            return ToolResult(
                success=False,
                error=f"Validation failed: {e.errors()}",
                duration_ms=duration(),
            )

        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                error="Weather API request timed out",
                duration_ms=duration(),
            )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                error=f"Weather API returned HTTP {e.response.status_code}",
                duration_ms=duration(),
            )

        except httpx.RequestError as e:
            return ToolResult(
                success=False,
                error=f"Network error: {str(e)}",
                duration_ms=duration(),
            )

        except (KeyError, ValueError) as e:
            return ToolResult(
                success=False,
                error=f"Invalid weather API response: {str(e)}",
                duration_ms=duration(),
            )

        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                duration_ms=duration(),
            )
