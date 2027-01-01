from typing import Any
from pydantic import Field
from pydantic import BaseModel


class ToolResult(BaseModel):
    success: bool
    data: Any | None = None
    error: str = ""
    duration_ms: float = 0.0
    meta_data: dict[str, Any] | None = None


class CurrentTimeArgs(BaseModel):
    pass


class CurrentWeatherArgs(BaseModel):
    city: str = Field(description="City to get the weather for.", default="")


class SearchKnowledgeBaseArgs(BaseModel):
    query: str = Field(
        description="The user's question, rewritten as a short, self-contained search query."
    )
