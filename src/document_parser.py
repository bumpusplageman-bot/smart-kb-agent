"""Multi-format document parser.

Supports PDF, Markdown, TXT, and DOCX files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    """Parsed document with metadata."""

    content: str
    source: str
    file_type: str
    metadata: dict | None = None

    @property
    def char_count(self) -> int:
        return len(self.content)


class DocumentParser:
    """Parse multiple document formats into plain text."""

    SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx", ".doc"}

    def parse(self, file_path: str) -> Document:
        """Parse a single document file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )

        parser_map = {
            ".pdf": self._parse_pdf,
            ".md": self._parse_text,
            ".txt": self._parse_text,
            ".docx": self._parse_docx,
            ".doc": self._parse_docx,
        }

        content = parser_map[ext](file_path)

        return Document(
            content=content,
            source=str(path.absolute()),
            file_type=ext,
            metadata={
                "filename": path.name,
                "size_bytes": path.stat().st_size,
            },
        )

    def parse_directory(self, dir_path: str) -> list[Document]:
        """Parse all supported documents in a directory."""
        documents = []
        dir_p = Path(dir_path)

        for file_path in sorted(dir_p.rglob("*")):
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self.parse(str(file_path))
                    documents.append(doc)
                except Exception as e:
                    print(f"Warning: Failed to parse {file_path}: {e}")

        return documents

    def _parse_pdf(self, file_path: str) -> str:
        """Parse PDF file using PyMuPDF."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("PyMuPDF is required for PDF parsing: pip install PyMuPDF")

        doc = fitz.open(file_path)
        pages = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                pages.append(text)
        doc.close()

        return "\n\n".join(pages)

    def _parse_text(self, file_path: str) -> str:
        """Parse plain text / Markdown file."""
        import chardet

        with open(file_path, "rb") as f:
            raw = f.read()

        detected = chardet.detect(raw)
        encoding = detected.get("encoding", "utf-8") or "utf-8"

        return raw.decode(encoding, errors="replace")

    def _parse_docx(self, file_path: str) -> str:
        """Parse DOCX file."""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError(
                "python-docx is required for DOCX parsing: pip install python-docx"
            )

        doc = DocxDocument(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
