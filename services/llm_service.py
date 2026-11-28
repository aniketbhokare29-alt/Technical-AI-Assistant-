"""Gemini-backed language model operations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from prompts import TECHNICAL_TUTOR_PROMPT


class MissingAPIKeyError(RuntimeError):
    """Raised when the Gemini API key has not been configured."""


class AssistantResponseError(RuntimeError):
    """Raised when Gemini cannot produce a usable answer."""


def stream_answer(
    question: str, history: Sequence[BaseMessage] = ()
) -> Iterator[str]:
    """Yield response text progressively using the current conversation history."""
    if not settings.google_api_key:
        raise MissingAPIKeyError
    if not question.strip():
        raise ValueError("Please enter a question.")

    try:
        model = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=settings.google_api_key,
            max_retries=2,
        )
        messages = [
            SystemMessage(content=TECHNICAL_TUTOR_PROMPT),
            *history,
            HumanMessage(content=question.strip()),
        ]
        yielded_text = False
        for chunk in model.stream(messages):
            text = getattr(chunk, "text", "")
            if isinstance(text, str) and text:
                yielded_text = True
                yield text
        if not yielded_text:
            raise AssistantResponseError("The model returned an empty response.")
    except AssistantResponseError:
        raise
    except Exception as exc:
        raise AssistantResponseError from exc
