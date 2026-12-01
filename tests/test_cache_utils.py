import time
from backend.utils.cache_utils import ResponseCache, SemanticResponseCache
import sqlite3

def test_cache_put_and_get():
    cache = ResponseCache()
    cache.put("What is IITPKD?", "An engineering institute.")

    assert cache.get("What is IITPKD?") == "An engineering institute."
    assert cache.get("Unknown question") is None

    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["size"] == 1


def test_cache_normalization():
    cache = ResponseCache()
    cache.put("  What is   IITPKD?  ", "An engineering institute.")

    assert cache.get("what is iitpkd?") == "An engineering institute."
    assert cache.get("What is IITPKD?") == "An engineering institute."


def test_cache_expiry():
    cache = ResponseCache(ttl_seconds=1)
    cache.put("Test expiry", "This will expire.")

    assert cache.get("Test expiry") == "This will expire."
    time.sleep(1.1)

    assert cache.get("Test expiry") is None
    assert cache.stats()["size"] == 0


def test_cache_eviction():
    cache = ResponseCache(max_size=2)

    cache.put("Q1", "A1")
    time.sleep(0.01)
    cache.put("Q2", "A2")
    time.sleep(0.01)

    assert cache.stats()["size"] == 2
    cache.put("Q3", "A3")

    assert cache.stats()["size"] == 2
    assert cache.get("Q1") is None
    assert cache.get("Q2") == "A2"
    assert cache.get("Q3") == "A3"


def test_cache_clear():
    cache = ResponseCache()
    cache.put("Q1", "A1")
    cache.get("Q1")
    cache.get("Q2")

    cache.clear()

    stats = cache.stats()
    assert stats["hits"] == 0
    assert stats["misses"] == 0
    assert stats["size"] == 0
    assert cache.get("Q1") is None


def test_semantic_cache_hit():
    vector_map = {
        "who is the director of iitpkd": [1.0, 0.0, 0.0],
        "tell me the director name": [0.99, 0.05, 0.0],
        "what are the bus timings": [0.0, 1.0, 0.0],
    }

    def mock_embed(text):
        return vector_map.get(text.lower().strip(), [0.0, 0.0, 1.0])

    cache = SemanticResponseCache(similarity_threshold=0.92, embed_fn=mock_embed)
    cache.put(
        "who is the director of iitpkd",
        "Dr. A. Seshadri Sekhar",
        source_urls=["https://iitpkd.ac.in/director-1"],
    )

    hit_meta = cache.get_with_meta("tell me the director name")
    assert hit_meta is not None
    answer, sources, hit_type = hit_meta
    assert answer == "Dr. A. Seshadri Sekhar"
    assert sources == ["https://iitpkd.ac.in/director-1"]
    assert hit_type == "semantic"

    assert cache.get("what are the bus timings") is None
    stats = cache.stats()
    assert stats["semantic_hits"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_semantic_cache_sqlite_persistence(tmp_path):
    db_file = str(tmp_path / "test_cache.db")
    vecs = {
        "bus to nila": [1.0, 0.0],
        "next bus nila": [0.99, 0.05],
    }

    cache1 = SemanticResponseCache(
        similarity_threshold=0.92,
        embed_fn=lambda q: vecs.get(q.lower().strip(), [0.0, 1.0]),
        db_path=db_file,
    )
    cache1.put("bus to nila", "Bus departs at 1:55 PM", source_urls=["https://iitpkd.ac.in/bus.pdf"])

    # Simulate process restart loading from the same SQLite DB
    cache2 = SemanticResponseCache(
        similarity_threshold=0.92,
        embed_fn=lambda q: vecs.get(q.lower().strip(), [0.0, 1.0]),
        db_path=db_file,
    )
    exact = cache2.get_with_meta("bus to nila")
    assert exact == ("Bus departs at 1:55 PM", ["https://iitpkd.ac.in/bus.pdf"], "exact")

    sem = cache2.get_with_meta("next bus nila")
    assert sem == ("Bus departs at 1:55 PM", ["https://iitpkd.ac.in/bus.pdf"], "semantic")


def test_semantic_cache_blocks_conflicting_qualifiers():
    """Prevents 'who is prev director' from falsely hitting 'who is iitpkd director' even at 0.99 similarity."""
    vecs = {
        "who is iitpkd director": [1.0, 0.0],
        "who is prev director of iitpkd": [0.995, 0.05],
        "who is the current director of iitpkd": [0.99, 0.05],
    }
    cache = SemanticResponseCache(
        similarity_threshold=0.94,
        embed_fn=lambda q: vecs[q.lower().strip()],
    )
    cache.put("who is iitpkd director", "Dr. A. Seshadri Sekhar")

    # Conflicting role qualifier ('prev') must NOT hit 'who is iitpkd director' despite 0.995 sim
    assert cache.get("who is prev director of iitpkd") is None
    # Non-conflicting paraphrase ('current' vs omitted? Wait: 'current' IS in qualifier set unless both share or query is plain)
    cache2 = SemanticResponseCache(
        similarity_threshold=0.94,
        embed_fn=lambda q: {"a": [1.0, 0.0], "b": [0.99, 0.05]}.get(q, [0.0, 1.0]),
    )
    cache2.put("a", "ans")
    assert cache2.get("b") == "ans"

    # Opposite directional routes must never collide
    dir_cache = SemanticResponseCache(
        similarity_threshold=0.94,
        embed_fn=lambda q: [1.0, 0.0],
    )
    dir_cache.put("bus from sahyadri to nila", "7:30 PM")
    assert dir_cache.get("bus from nila to sahyadri") is None

    # Branches (MME vs CSE), meals (breakfast vs dinner), and hostels/gyms must not collide
    qual_cache = SemanticResponseCache(
        similarity_threshold=0.94,
        embed_fn=lambda q: [1.0, 0.0],
    )
    qual_cache.put("what are mess breakfast timings?", "7:20 AM - 9:30 AM")
    assert qual_cache.get("what are mess dinner timings?") is None
    qual_cache.put("cse syllabus", "CSE courses")
    assert qual_cache.get("mme syllabus") is None
    qual_cache.put("dean", "List of Deans")
    assert qual_cache.get("dean academics") is None
    qual_cache.put("cse hod", "Dr Piyush")
    assert qual_cache.get("dse hod") is None
def test_put_survives_a_readonly_database(monkeypatch, tmp_path):
    cache = SemanticResponseCache(db_path=str(tmp_path / "c.db"))

    def fail(*args):
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(cache, "_save_db_entry", fail)
    cache.put("q", "a")
    assert cache.get("q") == "a"
    

