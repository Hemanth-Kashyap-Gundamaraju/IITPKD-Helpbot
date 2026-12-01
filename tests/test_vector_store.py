"""
Description: Unit tests for the quota and skip helpers in vector_store.py.
"""
from backend.DatabaseBuilder import vector_store
from backend.utils.chunk_id_utils import CONTENT_HASH_KEY, build_content_hash


class FakeChunk:
    def __init__(self, text):
        self.page_content = text
        self.metadata = {CONTENT_HASH_KEY: build_content_hash(text)}


def test_is_quota_error_true_for_google_quota_message():
    assert vector_store._is_quota_error(Exception("429 RESOURCE_EXHAUSTED. You exceeded...")) is True
    assert vector_store._is_quota_error(Exception("Error embedding content: 429 You exceeded your current quota")) is True


def test_is_quota_error_false_for_other_errors():
    assert vector_store._is_quota_error(Exception("connection reset")) is False


def test_is_unchanged_true_when_saved_code_matches():
    chunk = FakeChunk("same text")
    assert vector_store._is_unchanged(chunk, "id1", {"id1": build_content_hash("same text")}) is True


def test_is_unchanged_false_when_text_changed():
    chunk = FakeChunk("new text")
    assert vector_store._is_unchanged(chunk, "id1", {"id1": build_content_hash("old text")}) is False


def test_is_unchanged_false_when_chunk_is_not_in_pinecone():
    assert vector_store._is_unchanged(FakeChunk("text"), "id1", {}) is False


def test_is_unchanged_false_when_old_chunk_has_no_saved_code():
    assert vector_store._is_unchanged(FakeChunk("text"), "id1", {"id1": None}) is False


def test_keep_changed_uploads_only_new_and_changed_chunks(monkeypatch):
    same, changed, new = FakeChunk("same"), FakeChunk("changed v2"), FakeChunk("new")
    stored = {"1": build_content_hash("same"), "2": build_content_hash("changed v1")}
    monkeypatch.setattr(vector_store, "fetch_stored_hashes", lambda name, ids: stored)
    kept_chunks, kept_ids = vector_store._keep_changed("idx", [same, changed, new], ["1", "2", "3"])
    assert kept_ids == ["2", "3"]
    assert kept_chunks == [changed, new]