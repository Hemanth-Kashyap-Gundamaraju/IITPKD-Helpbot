"""
Description: Unit tests for backend.utils.chunking_utils. We use real
    LangChain Document objects (already installed) with short fake text.
"""
from langchain_core.documents import Document
from backend.utils.chunking_utils import (
    _is_long_enough,
    _remove_tiny_chunks,
    _add_page_title,
    chunk_documents,
    MIN_CHUNK_CHARACTERS,
)

LONG_TEXT = "This sentence is long enough to be a real chunk of text. " * 3


def test_is_long_enough_false_for_tiny_text():
    assert _is_long_enough(Document(page_content="Home")) is False


def test_is_long_enough_true_for_real_text():
    assert _is_long_enough(Document(page_content="x" * MIN_CHUNK_CHARACTERS)) is True


def test_remove_tiny_chunks_keeps_only_real_chunks():
    chunks = [Document(page_content="Home"), Document(page_content=LONG_TEXT)]
    result = _remove_tiny_chunks(chunks)
    assert len(result) == 1
    assert result[0].page_content == LONG_TEXT


def test_add_page_title_puts_title_on_top():
    chunk = Document(page_content="Body text", metadata={"title": "Faculty"})
    assert _add_page_title(chunk).page_content == "Page: Faculty\nBody text"


def test_add_page_title_leaves_chunk_alone_when_no_title():
    chunk = Document(page_content="Body text", metadata={})
    assert _add_page_title(chunk).page_content == "Body text"


def test_chunk_documents_adds_title_and_keeps_source():
    doc = Document(page_content=LONG_TEXT, metadata={"title": "Admission", "source": "https://a.com"})
    chunks = chunk_documents([doc])
    assert len(chunks) >= 1
    assert chunks[0].page_content.startswith("Page: Admission\n")
    assert chunks[0].metadata["source"] == "https://a.com"


def test_chunk_documents_returns_empty_list_for_tiny_page():
    doc = Document(page_content="Home", metadata={"title": "X"})
    assert chunk_documents([doc]) == []