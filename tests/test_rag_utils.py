"""Unit tests for document extraction and chunking utilities."""

import pytest

from backend.rag_service import build_chunks_from_file, chunk_text, extract_pages


def test_chunk_text_short_input():
    text = "Short document content."
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
    assert chunks == [text]


def test_chunk_text_overlap_and_splits():
    sentences = [f"Sentence number {i} has several words for testing chunk overlap." for i in range(25)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=250, chunk_overlap=50)
    assert len(chunks) > 3
    assert all(len(c) <= 260 for c in chunks)


def test_extract_pages_markdown():
    content = b"# Heading\n\nSome markdown content."
    pages = extract_pages(content, "notes.md")
    assert len(pages) == 1
    assert pages[0][0] is None
    assert "Heading" in pages[0][1]


def test_extract_pages_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_pages(b"data", "archive.zip")


def test_build_chunks_from_file():
    content = ("Paragraph one. " * 40 + "\n\n" + "Paragraph two. " * 40).encode("utf-8")
    chunks = build_chunks_from_file(content, "guide.txt", chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
