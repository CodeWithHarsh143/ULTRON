from pydantic import BaseModel


class AgentResult(BaseModel):
    success: bool
    total_iterations: int
    total_tool_calls: int
    error: str | None = None
    final_answer: str | None = None
    duration_ms: float = 0.0
