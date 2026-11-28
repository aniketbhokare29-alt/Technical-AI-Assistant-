"""Streamlit interface for Technical AI Assistant."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from chatbot import TechnicalChatbot
from config import settings
from services.llm_service import AssistantResponseError, MissingAPIKeyError
from services.memory_service import add_exchange, clear_history, create_history


def start_conversation() -> None:
    """Create and activate a conversation with a clean message history."""
    conversation_id = uuid4().hex
    st.session_state.conversations[conversation_id] = {
        "title": "New conversation",
        "history": create_history(),
    }
    st.session_state.active_conversation_id = conversation_id


def migrate_legacy_messages() -> None:
    """Preserve messages from the earlier single-chat version during hot reload."""
    old_messages = st.session_state.pop("messages", [])
    if not old_messages:
        return

    conversation = st.session_state.conversations[
        st.session_state.active_conversation_id
    ]
    history = conversation["history"]
    for message in old_messages:
        content = message.get("content", "")
        if message.get("role") == "user":
            history.append(HumanMessage(content=content))
            if conversation["title"] == "New conversation":
                conversation["title"] = content[:36].strip() or "Conversation"
        elif message.get("role") == "assistant":
            history.append(AIMessage(content=content))


st.set_page_config(
    page_title="Technical AI Assistant",
    page_icon="💡",
    layout="centered",
)

if "conversations" not in st.session_state:
    st.session_state.conversations = {}
    start_conversation()
    migrate_legacy_messages()
elif st.session_state.get("active_conversation_id") not in st.session_state.conversations:
    start_conversation()

conversation = st.session_state.conversations[
    st.session_state.active_conversation_id
]
history = conversation["history"]

st.markdown(
    """
    <style>
      .stApp { background: #0b1020; }
      [data-testid="stHeader"] { background: rgba(0, 0, 0, 0); }
      [data-testid="stSidebar"] { background: #10172a; }
      .block-container { max-width: 940px; padding-top: 1.6rem; padding-bottom: 7rem; }
      .hero { padding: .2rem 0 .25rem; }
      .hero h1 { margin-bottom: .2rem; letter-spacing: -.035em; }
      .hero p { color: #b8c1d9; font-size: 1.04rem; margin-bottom: .7rem; }
      .accent { color: #a78bfa; }
      [data-testid="stChatMessage"] {
        border: 1px solid rgba(148, 163, 184, .14);
        border-radius: 16px;
        padding: .75rem 1rem;
        background: rgba(30, 41, 59, .45);
        margin-bottom: .7rem;
      }
      div[data-testid="stChatInput"] textarea { border-radius: 14px; }
      @media (max-width: 640px) {
        .block-container { padding: 1rem .8rem 6rem; }
        [data-testid="stHorizontalBlock"] { gap: .5rem; }
        [data-testid="column"] { min-width: 100% !important; flex: 1 1 100% !important; }
      }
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

    st.divider()
    new_chat_col, clear_chat_col = st.columns(2)
    with new_chat_col:
        if st.button("＋ New chat", width="stretch"):
            start_conversation()
            st.rerun()
    with clear_chat_col:
        if st.button(
            "⌫ Clear chat",
            width="stretch",
            disabled=not history,
            help="Clear messages from the active conversation.",
        ):
            clear_history(history)
            conversation["title"] = "New conversation"
            st.rerun()

    st.markdown("**Chat history**")
    if len(st.session_state.conversations) == 1 and not history:
        st.caption("Your conversations will appear here.")
    for conversation_id, listed_conversation in reversed(
        list(st.session_state.conversations.items())
    ):
        title = listed_conversation["title"]
        if conversation_id == st.session_state.active_conversation_id:
            title = f"● {title}"
        if st.button(
            title,
            key=f"conversation-{conversation_id}",
            width="stretch",
        ):
            st.session_state.active_conversation_id = conversation_id
            st.rerun()

header_col, conversation_col = st.columns([3, 2])
with header_col:
    st.markdown(
        '<div class="hero"><h1>Technical AI Assistant</h1>'
        '<p>Your Personal AI-Powered <span class="accent">Technical Learning Companion</span></p></div>',
        unsafe_allow_html=True,
    )
with conversation_col:
    st.caption(f"CURRENT CHAT · {conversation['title']}")
st.divider()
st.caption("Programming · Computer science · AI · Software engineering")

for message in history:
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "🤖"):
        st.caption("You" if role == "user" else "Technical AI Assistant")
        st.markdown(message.text)

example_question = None
if not history:
    st.markdown("### Start with a question")
    st.markdown(
        "Get a clear explanation, a worked example, or help understanding a piece of code."
    )
    examples = [
        "Explain Python decorators with an example",
        "What is the difference between a stack and a queue?",
        "How does an SQL JOIN work?",
    ]
    columns = st.columns(2)
    for column, example in zip(columns, examples):
        if column.button(
            example,
            width="stretch",
            disabled=not bool(settings.google_api_key),
        ):
            example_question = example

chat_input = st.chat_input(
    "Ask a technical question...",
    disabled=not bool(settings.google_api_key),
)
question = example_question or chat_input

if question and question.strip():
    question = question.strip()
    with st.chat_message("user", avatar="🧑‍💻"):
        st.caption("You")
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            st.caption("Technical AI Assistant")
            with st.spinner("Thinking through your question..."):
                answer = st.write_stream(
                    TechnicalChatbot().stream_answer(question, history)
                )
            if not isinstance(answer, str) or not answer.strip():
                raise AssistantResponseError("The model returned an empty response.")
            add_exchange(history, question, answer)
            if conversation["title"] == "New conversation":
                conversation["title"] = question[:36].strip() or "Conversation"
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
