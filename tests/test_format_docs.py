"""
Description: Unit tests for format_docs() and its junk filter, using a
    tiny fake Document class.
"""
import config
from backend.chain_builder import format_docs


class FakeDoc:
    def __init__(self, content, source):
        self.page_content = content
        self.metadata = {"source": source}


def test_format_docs_skips_menu_chunk_with_many_new_lines():
    menu_doc = FakeDoc("\n".join(["Item"] * 20), "https://iitpkd.ac.in/a")
    good_doc = FakeDoc("Director is X.", "https://iitpkd.ac.in/b")
    result = format_docs([menu_doc, good_doc])
    assert "Director is X." in result
    assert "Item" not in result


def test_format_docs_never_treats_pdf_as_junk():
    pdf_doc = FakeDoc("\n".join(["Bus 9:00"] * 20), "https://x.com/bus.pdf")
    assert "Bus 9:00" in format_docs([pdf_doc])


def test_format_docs_keeps_only_top_k_clean_chunks():
    docs = [FakeDoc(f"Fact {i}", "https://iitpkd.ac.in") for i in range(config.RETRIEVER_TOP_K + 5)]
    result = format_docs(docs)
    assert result.count("Content:") == config.RETRIEVER_TOP_K