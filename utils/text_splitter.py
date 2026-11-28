"""Chunk LangChain documents into retrieval-friendly passages."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_CHUNKS_PER_FILE = 1500


def split_documents(documents: Sequence[Document]) -> list[Document]:
    """Split documents while preserving source and page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(list(documents))
    if len(chunks) > MAX_CHUNKS_PER_FILE:
        raise ValueError(
            f"This file creates too many sections (over {MAX_CHUNKS_PER_FILE})."
        )
    return chunks
