from config import settings
from openai import APIStatusError

"""Prompt definitions used by the agent."""

SYSTEM_PROMPT = "Act like a very humble agent and response under 100 words"


def _friendly_upstream_error(exc: Exception) -> str:
    """Maps an upstream/provider error to a short, honest user-facing message."""
    if isinstance(exc, APIStatusError):
        status = exc.status_code
        if status == 503:
            return (
                "The AI model is currently experiencing high demand. "
                "Please try again in a moment."
            )
        return f"The AI service returned an error ({status}). Please try again."
    if isinstance(exc, TimeoutError):
        return "The AI service timed out. Please try again."
    return "An unexpected error occurred while generating the answer."
