"""Tests for DocumentParser."""

import os
import tempfile

import pytest
from src.document_parser import DocumentParser


class TestDocumentParser:
    """Test document parsing for various formats."""

    def test_parse_txt_file(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("Hello, this is a test document.\nSecond line here.")
            f.flush()
            path = f.name

        try:
            parser = DocumentParser()
            doc = parser.parse(path)
            assert "Hello" in doc.content
            assert "Second line" in doc.content
            assert doc.file_type == ".txt"
            assert doc.char_count > 0
        finally:
            os.unlink(path)

    def test_parse_markdown_file(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write("# Title\n\nThis is a **markdown** document.\n\n## Section 2\n\nMore content.")
            f.flush()
            path = f.name

        try:
            parser = DocumentParser()
            doc = parser.parse(path)
            assert "Title" in doc.content
            assert "markdown" in doc.content
            assert doc.file_type == ".md"
        finally:
            os.unlink(path)

    def test_parse_nonexistent_file(self):
        parser = DocumentParser()
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/path/file.txt")

    def test_parse_unsupported_format(self):
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"data")
            path = f.name

        try:
            parser = DocumentParser()
            with pytest.raises(ValueError, match="Unsupported"):
                parser.parse(path)
        finally:
            os.unlink(path)

    def test_parse_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            for i in range(3):
                with open(os.path.join(tmpdir, f"doc{i}.txt"), "w") as f:
                    f.write(f"Document {i} content.")

            # Create an unsupported file (should be skipped)
            with open(os.path.join(tmpdir, "skip.xyz"), "w") as f:
                f.write("skip me")

            parser = DocumentParser()
            docs = parser.parse_directory(tmpdir)
            assert len(docs) == 3

    def test_document_metadata(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("Test content")
            f.flush()
            path = f.name

        try:
            parser = DocumentParser()
            doc = parser.parse(path)
            assert doc.metadata is not None
            assert "filename" in doc.metadata
            assert "size_bytes" in doc.metadata
            assert doc.metadata["size_bytes"] > 0
        finally:
            os.unlink(path)
