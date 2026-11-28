"""Streamlit interface for Technical AI Assistant."""

from __future__ import annotations

import streamlit as st

from chatbot import TechnicalChatbot
from config import settings
from services.llm_service import AssistantResponseError, MissingAPIKeyError

st.set_page_config(
    page_title="Technical AI Assistant",
    page_icon="💡",
    layout="centered",
)

st.markdown(
    """
    <style>
      .stApp { background: #0b1020; }
      [data-testid="stHeader"] { background: rgba(0, 0, 0, 0); }
      .hero { padding: 1.25rem 0 0.5rem; }
      .hero h1 { margin-bottom: 0.25rem; }
      .hero p { color: #b8c1d9; font-size: 1.05rem; }
      .accent { color: #a78bfa; }
      [data-testid="stChatMessage"] {
        border: 1px solid rgba(148, 163, 184, .14);
        border-radius: 16px;
        padding: .8rem 1rem;
        background: rgba(30, 41, 59, .45);
      }
      div[data-testid="stChatInput"] textarea { border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 💡 Technical AI Assistant")
    st.caption("Your Personal AI-Powered Technical Learning Companion")
    st.divider()
    st.markdown("**Model**")
    st.code(settings.gemini_model, language=None)
    if settings.google_api_key:
        st.success("Gemini API key is configured", icon="🔐")
    else:
        st.warning("Gemini API key is not configured", icon="🔑")
        st.markdown(
            "Copy `.env.example` to `.env`, then set `GOOGLE_API_KEY` to your "
            "Google AI Studio key. Restart the app after saving."
        )

st.markdown(
    '<div class="hero"><h1>Technical AI Assistant</h1>'
    '<p>Your Personal AI-Powered <span class="accent">Technical Learning Companion</span></p></div>',
    unsafe_allow_html=True,
)
st.caption("Ask about programming, computer science, AI, and software engineering.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

example_question = None
if not st.session_state.messages:
    st.markdown("### What would you like to learn?")
    examples = [
        "Explain Python decorators with an example",
        "What is the difference between a stack and a queue?",
        "How does an SQL JOIN work?",
    ]
    columns = st.columns(len(examples))
    for column, example in zip(columns, examples):
        if column.button(example, width="stretch", disabled=not settings.google_api_key):
            example_question = example

chat_input = st.chat_input(
    "Ask a technical question...",
    disabled=not bool(settings.google_api_key),
)
question = example_question or chat_input

if question and question.strip():
    question = question.strip()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking through your question..."):
                answer = TechnicalChatbot().answer(question)
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except MissingAPIKeyError:
            st.error(
                "The Gemini API key is missing. Add `GOOGLE_API_KEY` to your "
                "`.env` file, then restart the app."
            )
        except AssistantResponseError:
            st.error(
                "Gemini could not answer this request. Check your API key, "
                "internet connection, and Google AI Studio quota, then try again."
            )
        except ValueError as exc:
            st.info(str(exc))
