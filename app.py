"""Streamlit interface for Technical AI Assistant."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from chatbot import TechnicalChatbot
from config import settings
from services.llm_service import AssistantResponseError
from services.memory_service import add_exchange, clear_history, create_history
from services.rag_service import (
    RAGServiceError,
    build_faiss_index,
    document_id,
    index_uploaded_document,
    retrieve_relevant_documents,
    retrieval_query,
)
from utils.document_loader import DocumentProcessingError, safe_display_name


def start_conversation() -> str:
    """Create and activate a conversation with a clean message history."""
    conversation_id = uuid4().hex
    st.session_state.conversations[conversation_id] = {
        "title": "New conversation",
        "history": create_history(),
    }
    st.session_state.active_conversation_id = conversation_id
    return conversation_id


def migrate_legacy_messages() -> None:
    """Keep messages from the earlier single-chat version during hot reload."""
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
if "uploaded_documents" not in st.session_state:
    st.session_state.uploaded_documents = {}
if "rag_index" not in st.session_state:
    st.session_state.rag_index, st.session_state.rag_index_documents = (
        build_faiss_index(st.session_state.uploaded_documents)
    )

for stored_conversation in st.session_state.conversations.values():
    stored_history = stored_conversation.get("history", [])
    if not isinstance(stored_history, list):
        stored_conversation["history"] = list(
            getattr(stored_history, "messages", [])
        )

conversation = st.session_state.conversations[
    st.session_state.active_conversation_id
]
history = conversation["history"]

with st.sidebar:
    st.markdown("## 💡 Technical AI Assistant")
    st.caption("Your Personal AI-Powered Technical Learning Companion")
    st.divider()
    st.markdown("**Ask, learn, and build**")
    st.caption(
        "Explore technical ideas, get help with code, or add a PDF/TXT below "
        "to ask questions about your own notes."
    )

    st.divider()
    st.markdown("**Document knowledge base**")
    st.caption(
        "Select PDF or TXT files, then add them to the knowledge base before asking questions. "
        "Document text is sent to Gemini for search and kept in this session."
    )
    uploaded_files = st.file_uploader(
        "Choose technical documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        max_upload_size=20,
        key="rag_document_upload",
        help="PDF and UTF-8 TXT files, up to 20 MB each.",
    )
    pending_uploads = [
        uploaded_file
        for uploaded_file in uploaded_files or []
        if document_id(
            safe_display_name(uploaded_file.name), uploaded_file.getvalue()
        )
        not in st.session_state.uploaded_documents
    ]
    if pending_uploads and not settings.google_api_key:
        st.warning("Configure your Gemini API key before adding documents.")
    elif pending_uploads:
        st.info(
            "Your file is selected, but it is not available to the chat yet. "
            "Click **Add selected documents** below and wait for the success message."
        )
    if st.button(
        "＋ Add selected documents",
        width="stretch",
        disabled=not uploaded_files or not bool(settings.google_api_key),
    ):
        if len(st.session_state.uploaded_documents) >= 10:
            st.error(
                "Remove a document before adding more. The limit is 10 documents per session."
            )
        else:
            added_count = 0
            with st.spinner("Extracting text and creating embeddings..."):
                for uploaded_file in uploaded_files:
                    content = uploaded_file.getvalue()
                    try:
                        cleaned_name = safe_display_name(uploaded_file.name)
                        uploaded_id = document_id(cleaned_name, content)
                        if uploaded_id in st.session_state.uploaded_documents:
                            st.info("This file is already in the knowledge base.")
                            continue
                        if len(st.session_state.uploaded_documents) >= 10:
                            st.error("The 10 document session limit has been reached.")
                            break
                        indexed_document = index_uploaded_document(
                            cleaned_name, content
                        )
                        st.session_state.uploaded_documents[indexed_document["id"]] = (
                            indexed_document
                        )
                        added_count += 1
                    except (DocumentProcessingError, RAGServiceError, ValueError) as exc:
                        st.error(f"Could not add {uploaded_file.name}: {exc}")
            if added_count:
                st.session_state.rag_index, st.session_state.rag_index_documents = (
                    build_faiss_index(st.session_state.uploaded_documents)
                )
                st.success(f"Added {added_count} document(s) to the knowledge base.")

    if st.session_state.uploaded_documents:
        st.caption("Available in this session")
        for uploaded_id, document in list(
            st.session_state.uploaded_documents.items()
        ):
            document_col, remove_col = st.columns([5, 1])
            document_col.text(
                f"{document['name']} · {document['chunk_count']} sections"
            )
            if remove_col.button(
                "×",
                key=f"remove-document-{uploaded_id}",
                help=f"Remove {document['name']} from this session's knowledge base.",
            ):
                del st.session_state.uploaded_documents[uploaded_id]
                st.session_state.rag_index, st.session_state.rag_index_documents = (
                    build_faiss_index(st.session_state.uploaded_documents)
                )
                st.rerun()
    else:
        st.caption("No documents added yet.")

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
    content = message.text
    with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "🤖"):
        st.caption("You" if role == "user" else "Technical AI Assistant")
        st.markdown(content)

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
            retrieved_documents = []
            with st.spinner("Thinking through your question..."):
                if st.session_state.uploaded_documents:
                    retrieved_documents = retrieve_relevant_documents(
                        retrieval_query(question, history),
                        st.session_state.rag_index,
                        st.session_state.rag_index_documents,
                    )
                answer = st.write_stream(
                    TechnicalChatbot().stream_answer(
                        question,
                        history,
                        retrieved_documents,
                    )
                )
            if not isinstance(answer, str) or not answer.strip():
                raise AssistantResponseError("The model returned an empty response.")
            add_exchange(history, question, answer)
            if conversation["title"] == "New conversation":
                conversation["title"] = question[:36].strip() or "Conversation"
            if st.session_state.uploaded_documents and not retrieved_documents:
                st.caption(
                    "No relevant passage was found in the uploaded documents; "
                    "this answer uses the assistant's general knowledge."
                )
            if retrieved_documents:
                with st.expander("Sources from your documents", expanded=False):
                    seen_sources = set()
                    for document in retrieved_documents:
                        source = document.metadata.get("source", "Uploaded document")
                        page = document.metadata.get("page")
                        reference = (source, page)
                        if reference in seen_sources:
                            continue
                        seen_sources.add(reference)
                        page_label = f"page {page}" if page else "text file"
                        st.text(f"{source} · {page_label}")
        except RAGServiceError as exc:
            st.error(str(exc))
        except AssistantResponseError:
            st.error(
                "Gemini could not answer this request. Check your API key, "
                "internet connection, and Google AI Studio quota, then try again."
            )
        except ValueError as exc:
            st.info(str(exc))
