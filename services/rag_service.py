"""Embedding, FAISS indexing, and retrieval for uploaded technical documents."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import settings
from utils.document_loader import DocumentProcessingError, UploadedDocumentLoader
from utils.text_splitter import split_documents

TOP_K = 4
MIN_COSINE_SIMILARITY = 0.2


class RAGServiceError(RuntimeError):
    """Raised when document embeddings or retrieval cannot be completed."""


def _create_embedder() -> GoogleGenerativeAIEmbeddings:
    if not settings.google_api_key:
        raise RAGServiceError("A Gemini API key is required to index documents.")
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )


def document_id(filename: str, content: bytes) -> str:
    """Return a stable identifier for a filename and its exact contents."""
    digest = hashlib.sha256()
    digest.update(filename.encode("utf-8", errors="replace"))
    digest.update(b"\0")
    digest.update(content)
    return digest.hexdigest()


def index_uploaded_document(filename: str, content: bytes) -> dict[str, Any]:
    """Validate, load, split, and embed one uploaded PDF or TXT file."""
    loader = UploadedDocumentLoader(filename, content)
    documents = loader.load()
    chunks = split_documents(documents)
    if not chunks:
        raise DocumentProcessingError("No text sections were available to index.")

    try:
        embedder = _create_embedder()
        vectors = embedder.embed_documents(
            [chunk.page_content for chunk in chunks]
        )
    except RAGServiceError:
        raise
    except Exception as exc:
        raise RAGServiceError(
            "Google could not create document embeddings. Check your API key, "
            "connection, and Gemini API access."
        ) from exc

    if len(vectors) != len(chunks) or not vectors:
        raise RAGServiceError("The embedding service returned an incomplete result.")

    return {
        "id": document_id(loader.filename, content),
        "name": loader.filename,
        "chunk_count": len(chunks),
        "chunks": chunks,
        "vectors": vectors,
    }


def retrieval_query(question: str, history: Sequence[BaseMessage]) -> str:
    """Include recent turns so short follow-ups can retrieve the right passage."""
    recent_text = [
        message.text.strip()
        for message in history[-6:]
        if isinstance(message.text, str) and message.text.strip()
    ]
    return "\n".join([*recent_text, question]).strip()


def build_faiss_index(
    uploaded_documents: Mapping[str, Mapping[str, Any]],
) -> tuple[Any | None, list[Document]]:
    """Build a cosine-similarity FAISS index from cached session embeddings."""
    records = [record for record in uploaded_documents.values() if record.get("chunks")]
    if not records:
        return None, []

    documents: list[Document] = []
    vectors: list[list[float]] = []
    for record in records:
        record_chunks = record["chunks"]
        record_vectors = record["vectors"]
        if len(record_chunks) != len(record_vectors):
            continue
        documents.extend(record_chunks)
        vectors.extend(record_vectors)

    if not vectors:
        return None, []

    try:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise RAGServiceError("The document embeddings have an invalid shape.")

        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
    except Exception as exc:
        raise RAGServiceError(
            "The uploaded document embeddings could not be added to the FAISS index."
        ) from exc
    return index, documents


def retrieve_relevant_documents(
    query: str,
    index: Any | None,
    indexed_documents: Sequence[Document],
) -> list[Document]:
    """Retrieve the best matching passages from the session's FAISS index."""
    if index is None or not indexed_documents:
        return []

    try:
        embedder = _create_embedder()
        query_vector = embedder.embed_query(query)
        query_matrix = np.asarray([query_vector], dtype=np.float32)
        if query_matrix.ndim != 2 or query_matrix.shape[1] != index.d:
            raise RAGServiceError("The document and query embeddings do not match.")
        faiss.normalize_L2(query_matrix)
        scores, positions = index.search(
            query_matrix, min(TOP_K, len(indexed_documents))
        )
    except RAGServiceError:
        raise
    except Exception as exc:
        raise RAGServiceError(
            "Google could not search the uploaded documents. Check your API key, "
            "connection, and Gemini API access."
        ) from exc

    matches: list[Document] = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0 or float(score) < MIN_COSINE_SIMILARITY:
            continue
        match = indexed_documents[int(position)]
        metadata = {**match.metadata, "similarity": float(score)}
        matches.append(
            Document(page_content=match.page_content, metadata=metadata)
        )
    return matches
