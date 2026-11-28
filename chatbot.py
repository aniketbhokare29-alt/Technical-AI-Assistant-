"""Small application-facing interface for the technical assistant."""

from services.llm_service import generate_answer


class TechnicalChatbot:
    """Connect the tutoring prompt and Gemini service to the UI."""

    def answer(self, question: str) -> str:
        return generate_answer(question)
