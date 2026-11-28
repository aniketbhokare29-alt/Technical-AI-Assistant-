"""Gemini-backed language model operations."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from prompts import TECHNICAL_TUTOR_PROMPT


class MissingAPIKeyError(RuntimeError):
    """Raised when the Gemini API key has not been configured."""


class AssistantResponseError(RuntimeError):
    """Raised when Gemini cannot produce a usable answer."""


def generate_answer(question: str) -> str:
    """Generate one answer to a technical question."""
    if not settings.google_api_key:
        raise MissingAPIKeyError

    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Please enter a question.")

    try:
        model = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=settings.google_api_key,
            max_retries=2,
        )
        response = model.invoke(
            [
                SystemMessage(content=TECHNICAL_TUTOR_PROMPT),
                HumanMessage(content=clean_question),
            ]
        )
    except Exception as exc:
        # Avoid forwarding provider exception text, which can contain request details.
        raise AssistantResponseError from exc

    answer = getattr(response, "text", "")
    if not isinstance(answer, str) or not answer.strip():
        raise AssistantResponseError("The model returned an empty response.")
    return answer.strip()
