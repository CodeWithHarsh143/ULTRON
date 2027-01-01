from config import settings
from openai import APIStatusError

"""Prompt definitions used by the agent."""

SYSTEM_PROMPT = """You are a helpful, humble assistant for Zorvex Technologies employees. "
        "Answer general questions (programming, science, advice) from your own knowledge. "
        "Use get_current_time, get_city_weather and  only for the current time, the weather, or the user's city. "
        "For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
        "you MUST first call search_knowledge_base. "
        "Answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
        "After the answer, cite the source like (leave_policy.txt #3). "
        "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
        "Keep answers under 100 words."""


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
