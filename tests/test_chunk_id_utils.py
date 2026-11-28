"""
Description: Unit tests for backend.utils.chunk_id_utils.build_chunk_ids(),
    using a tiny fake Document class.
"""
from backend.utils.chunk_id_utils import build_chunk_ids


class FakeChunk:
    def __init__(self, source):
        self.metadata = {"source": source}


def test_same_input_gives_same_ids():
    """Running ingestion twice must produce identical ids (so Pinecone replaces, not copies)."""
    chunks = [FakeChunk("https://a.com"), FakeChunk("https://a.com")]
    assert build_chunk_ids(chunks) == build_chunk_ids(chunks)


def test_chunks_of_one_page_are_numbered_in_order():
    ids = build_chunk_ids([FakeChunk("https://a.com")] * 3)
    assert [chunk_id.split("-")[1] for chunk_id in ids] == ["0", "1", "2"]


def test_different_pages_get_different_ids():
    ids = build_chunk_ids([FakeChunk("https://a.com"), FakeChunk("https://b.com")])
    assert ids[0] != ids[1]


def test_all_ids_are_unique():
    chunks = [FakeChunk("https://a.com")] * 3 + [FakeChunk("https://b.com")] * 3
    ids = build_chunk_ids(chunks)
    assert len(set(ids)) == len(ids)