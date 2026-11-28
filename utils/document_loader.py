"""Validated in-memory document loaders for PDF and UTF-8 TXT uploads."""

from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath
from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PdfReader

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 300


class DocumentProcessingError(ValueError):
    """Raised when an uploaded file cannot safely be read as supported text."""


def safe_display_name(filename: str) -> str:
    """Return only the final path component for use in the UI and metadata."""
    name = filename.replace("\\", "/").split("/")[-1].strip()
    if not name or len(name) > 255:
        raise DocumentProcessingError("The uploaded filename is invalid.")
    return name


class UploadedDocumentLoader(BaseLoader):
    """Load a PDF page by page or a UTF-8 text file from upload bytes."""

    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = safe_display_name(filename)
        self.content = content
        self.extension = PurePosixPath(self.filename).suffix.lower()

        if self.extension not in {".pdf", ".txt"}:
            raise DocumentProcessingError("Only PDF and TXT files are supported.")
        if not content:
            raise DocumentProcessingError("The uploaded file is empty.")
        if len(content) > MAX_FILE_BYTES:
            raise DocumentProcessingError("Files must be 20 MB or smaller.")

    def lazy_load(self) -> Iterator[Document]:
        if self.extension == ".txt":
            yield from self._load_text()
            return
        yield from self._load_pdf()

    def _load_text(self) -> Iterator[Document]:
        try:
            text = self.content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(
                "TXT files must use UTF-8 text encoding."
            ) from exc

        if "\x00" in text:
            raise DocumentProcessingError("The TXT file contains binary data.")
        if not text:
            raise DocumentProcessingError("No readable text was found in the TXT file.")

        yield Document(
            page_content=text,
            metadata={"source": self.filename},
        )

    def _load_pdf(self) -> Iterator[Document]:
        if b"%PDF-" not in self.content[:1024]:
            raise DocumentProcessingError("This file does not appear to be a PDF.")

        try:
            reader = PdfReader(BytesIO(self.content), strict=False)
            if reader.is_encrypted:
                raise DocumentProcessingError(
                    "Password-protected PDFs are not supported."
                )
            if len(reader.pages) > MAX_PDF_PAGES:
                raise DocumentProcessingError(
                    f"PDFs are limited to {MAX_PDF_PAGES} pages."
                )
            pages = [page.extract_text() or "" for page in reader.pages]
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                "The PDF could not be opened. Check that it is a valid, readable PDF."
            ) from exc

        readable_pages = [
            (page_number, text.strip())
            for page_number, text in enumerate(pages, start=1)
            if text.strip()
        ]
        if not readable_pages:
            raise DocumentProcessingError(
                "No extractable text was found. Scanned PDFs need OCR and are not supported yet."
            )

        for page_number, text in readable_pages:
            yield Document(
                page_content=text,
                metadata={"source": self.filename, "page": page_number},
            )
