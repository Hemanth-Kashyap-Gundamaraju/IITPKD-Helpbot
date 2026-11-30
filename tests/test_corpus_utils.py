"""
Description: Unit tests for backend.utils.corpus_utils. A temporary folder
    is used, so the real corpus file is never touched.
"""
import json
import config
from backend.utils import corpus_utils
from backend.utils.corpus_utils import sync_documents_into_corpus, get_corpus_path

WEBSITE_SOURCE = "https://iitpkd.ac.in/a"
PDF_SOURCE = "https://iitpkd.ac.in/bus.pdf"


class FakeDoc:
    def __init__(self, text, source):
        self.page_content = text
        self.metadata = {"source": source}


def _use_temp_project(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)


def _saved_texts():
    items = json.loads(get_corpus_path().read_text(encoding=corpus_utils.CORPUS_ENCODING))
    return [item["page_content"] for item in items]


def test_creates_the_file_when_it_does_not_exist(monkeypatch, tmp_path):
    _use_temp_project(monkeypatch, tmp_path)
    sync_documents_into_corpus([FakeDoc("web text", WEBSITE_SOURCE)])
    assert _saved_texts() == ["web text"]


def test_website_sync_keeps_pdf_pages(monkeypatch, tmp_path):
    _use_temp_project(monkeypatch, tmp_path)
    sync_documents_into_corpus([FakeDoc("bus table", PDF_SOURCE)])
    sync_documents_into_corpus([FakeDoc("web text", WEBSITE_SOURCE)])
    assert sorted(_saved_texts()) == ["bus table", "web text"]


def test_same_source_is_replaced_not_duplicated(monkeypatch, tmp_path):
    _use_temp_project(monkeypatch, tmp_path)
    sync_documents_into_corpus([FakeDoc("old text", WEBSITE_SOURCE)])
    sync_documents_into_corpus([FakeDoc("new text", WEBSITE_SOURCE)])
    assert _saved_texts() == ["new text"]


def test_broken_file_is_not_overwritten(monkeypatch, tmp_path):
    _use_temp_project(monkeypatch, tmp_path)
    corpus_path = get_corpus_path()
    corpus_path.parent.mkdir(parents=True)
    corpus_path.write_text("not json", encoding="utf-8")
    sync_documents_into_corpus([FakeDoc("web text", WEBSITE_SOURCE)])
    assert corpus_path.read_text(encoding="utf-8") == "not json"