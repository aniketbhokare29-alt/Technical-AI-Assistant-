"""Small application-facing interface for the technical assistant."""

from collections.abc import Iterator, Sequence

from langchain_core.messages import BaseMessage

from services.llm_service import stream_answer


class TechnicalChatbot:
    """Connect the tutoring prompt and Gemini service to the UI."""

    def stream_answer(
        self, question: str, history: Sequence[BaseMessage] = ()
    ) -> Iterator[str]:
        return stream_answer(question, history)
