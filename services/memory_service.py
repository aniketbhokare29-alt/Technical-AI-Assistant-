"""Helpers for isolated, in-memory LangChain conversation histories."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def create_history() -> list[BaseMessage]:
    """Create a fresh history for one conversation."""
    return []


def add_exchange(
    history: list[BaseMessage], question: str, answer: str
) -> None:
    """Save a completed user/assistant exchange to this conversation only."""
    history.extend(
        [HumanMessage(content=question), AIMessage(content=answer)]
    )


def clear_history(history: list[BaseMessage]) -> None:
    """Remove all turns from one conversation without touching other chats."""
    history.clear()
