import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

# Asymmetric modifiers whose presence in only one query changes intent (e.g. "ex director" vs "director")
ASYMMETRIC_MODIFIERS: Set[str] = {
    "ex", "former", "previous", "prev", "past", "old", "founding",
    "not", "never", "without", "except",
}

# Attribute sets where differing non-empty selections (or one-sided branch/day/year filters) conflict
STRICT_DISJOINT_TOKENS: Set[str] = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "holiday", "holidays",
    "cse", "cs", "dse", "ds", "ee", "ece", "ce", "mme", "mechanical", "electrical", "civil", "materials", "metallurgical",
    "btech", "mtech", "msc", "phd", "ug", "pg", "dual",
    "academics", "academic", "administration", "admin", "affairs", "students", "student", "icsr", "infrastructure", "research", "faculty",
    "hod", "head", "dean", "director", "registrar", "chairman", "warden",
    "placement", "placements", "admission", "admissions", "exam", "exams", "syllabus", "curriculum", "scholarship", "scholarships",
    "convocation", "nirf", "techin", "cif", "chandra", "hpc",
    "nila", "sahyadri", "town", "city", "stadium",
    "kedaram", "malhar", "amul", "canteen", "mess",
    "breakfast", "lunch", "snacks", "dinner",
    "boys", "girls", "men", "women",
    "tilang", "brindavani", "saveri", "bageshri",
    "2021", "2022", "2023", "2024", "2025", "2026", "2027",
}

MUTUALLY_EXCLUSIVE_GROUPS: List[Set[str]] = [
    {"first", "next", "last"},
]
CACHE_DISK_FAILED_MESSAGE = "[WARN] Cache disk write failed (the memory cache still works): {error}"


def has_conflicting_qualifiers(query_a: str, query_b: str) -> bool:
    """Rejects semantic cache hits when role/temporal modifiers, days, branches, or years conflict."""
    toks_a = set(re.findall(r"\w+", query_a.lower()))
    toks_b = set(re.findall(r"\w+", query_b.lower()))

    if (toks_a & ASYMMETRIC_MODIFIERS) != (toks_b & ASYMMETRIC_MODIFIERS):
        return True

    if (toks_a & STRICT_DISJOINT_TOKENS) != (toks_b & STRICT_DISJOINT_TOKENS):
        return True

    # Uppercase 'ME' refers to Mechanical Engineering; lowercase 'me' is a common pronoun ("tell me")
    me_a = bool(re.search(r"\bME\b", query_a))
    me_b = bool(re.search(r"\bME\b", query_b))
    if me_a != me_b:
        return True

    for group in MUTUALLY_EXCLUSIVE_GROUPS:
        ga = toks_a & group
        gb = toks_b & group
        if ga and gb and ga != gb:
            return True

    # Detect opposite transit directions (e.g. "sahyadri to nila" vs "nila to sahyadri")
    place_tokens = {"nila", "sahyadri", "town", "city", "stadium", "iit", "iitpkd", "palakkad", "kanjikode"}
    dir_a = [pair for pair in re.findall(r"\b(\w+)\s+to\s+(\w+)\b", query_a.lower()) if pair[0] in place_tokens or pair[1] in place_tokens]
    dir_b = [pair for pair in re.findall(r"\b(\w+)\s+to\s+(\w+)\b", query_b.lower()) if pair[0] in place_tokens or pair[1] in place_tokens]
    if dir_a and dir_b and dir_a != dir_b:
        return True

    return False


class SemanticResponseCache:
    """
    Two-tier thread-safe cache for LLM responses with optional SQLite persistence:
    1. Exact match lookup via normalized SHA-256 hash (O(1)).
    2. Semantic vector lookup via cosine similarity over question embeddings,
       guarded by a lexical qualifier check to block antonym/role false hits.
    """

    def __init__(
        self,
        ttl_seconds: int = 86400,
        max_size: int = 1000,
        similarity_threshold: float = 0.94,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        db_path: Optional[str] = None,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self.embed_fn = embed_fn
        self.db_path = db_path

        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._hits = 0
        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0

        if self.db_path:
            self._init_db()
            self._load_from_db()

    def _init_db(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    source_urls TEXT DEFAULT '[]',
                    timestamp REAL NOT NULL,
                    embedding BLOB
                )
                """
            )
            conn.commit()

    def _load_from_db(self):
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT cache_key, question, answer, source_urls, timestamp, embedding FROM response_cache"
            ).fetchall()

        expired = []
        for key, question, answer, source_urls_json, ts, emb_blob in rows:
            if now - ts > self.ttl_seconds:
                expired.append(key)
                continue
            emb = np.frombuffer(emb_blob, dtype=np.float32).copy() if emb_blob else None
            try:
                sources = json.loads(source_urls_json or "[]")
            except Exception:
                sources = []
            self._cache[key] = {
                "question": question,
                "answer": answer,
                "source_urls": sources,
                "timestamp": ts,
                "embedding": emb,
            }

        if expired:
            self._delete_db_keys(expired)

    def _delete_db_keys(self, keys: List[str]):
        if not self.db_path or not keys:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany("DELETE FROM response_cache WHERE cache_key = ?", [(k,) for k in keys])
            conn.commit()

    def _save_db_entry(self, key: str, entry: Dict[str, Any]):
        if not self.db_path:
            return
        emb_bytes = entry["embedding"].astype(np.float32).tobytes() if entry["embedding"] is not None else None
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO response_cache
                (cache_key, question, answer, source_urls, timestamp, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    entry["question"],
                    entry["answer"],
                    json.dumps(entry.get("source_urls", [])),
                    entry["timestamp"],
                    emb_bytes,
                ),
            )
            conn.commit()
    def _run_disk_step(self, step, *args):
        """
        Description: Runs one disk action (save or delete). If the disk
            refuses (for example a read-only database), it only prints a
            warning, because the cache in memory still works and the user
            must still get the answer.
        Inputs: step (a method), args (what to give it). Reads global
            CACHE_DISK_FAILED_MESSAGE.
        Outputs: no return value.
        Dependencies: uses sqlite3.Error.
        Utilities: called by get_with_meta() and put().
        """
        try:
            step(*args)
        except sqlite3.Error as error:
            print(CACHE_DISK_FAILED_MESSAGE.format(error=error))

    @staticmethod
    def _normalize_question(question: str) -> str:
        return " ".join(question.lower().strip().split())

    @staticmethod
    def _make_key(question: str) -> str:
        normalized = SemanticResponseCache._normalize_question(question)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get_with_meta(self, question: str) -> Optional[Tuple[str, List[str], str]]:
        """
        Looks up an answer and returns (answer, source_urls, hit_type) where hit_type is
        'exact' or 'semantic'. Returns None on cache miss.
        """
        key = self._make_key(question)
        now = time.time()
        expired_keys: List[str] = []

        with self._lock:
            if key in self._cache:
                entry = self._cache[key]
                if now - entry["timestamp"] <= self.ttl_seconds:
                    self._hits += 1
                    self._exact_hits += 1
                    return entry["answer"], list(entry.get("source_urls", [])), "exact"
                del self._cache[key]
                expired_keys.append(key)

            if self.embed_fn and len(self._cache) > 0:
                try:
                    query_vec = np.array(self.embed_fn(question), dtype=np.float32)
                    norm_q = np.linalg.norm(query_vec)
                    if norm_q > 0:
                        query_vec = query_vec / norm_q
                        best_sim = -1.0
                        best_entry = None

                        for c_key, c_entry in list(self._cache.items()):
                            if now - c_entry["timestamp"] > self.ttl_seconds:
                                expired_keys.append(c_key)
                                del self._cache[c_key]
                                continue

                            if has_conflicting_qualifiers(question, c_entry["question"]):
                                continue

                            cached_vec = c_entry.get("embedding")
                            if cached_vec is not None and cached_vec.shape == query_vec.shape:
                                sim = float(np.dot(query_vec, cached_vec))
                                if sim > best_sim:
                                    best_sim = sim
                                    best_entry = c_entry

                        if best_sim >= self.similarity_threshold and best_entry is not None:
                            self._hits += 1
                            self._semantic_hits += 1
                            self._delete_db_keys(expired_keys)
                            return (
                                best_entry["answer"],
                                list(best_entry.get("source_urls", [])),
                                "semantic",
                            )
                except Exception:
                    pass

            self._misses += 1

        if expired_keys:
            self._run_disk_step(self._delete_db_keys, expired_keys)
        return None

    def get(self, question: str) -> Optional[str]:
        """Retrieves cached answer string if present and valid."""
        res = self.get_with_meta(question)
        return res[0] if res is not None else None

    def put(
        self,
        question: str,
        answer: str,
        embedding: Optional[List[float]] = None,
        source_urls: Optional[List[str]] = None,
    ):
        """Stores answer, source URLs, timestamp, and normalized embedding vector."""
        key = self._make_key(question)
        norm_vec = None

        if embedding is not None:
            vec = np.array(embedding, dtype=np.float32)
            norm = np.linalg.norm(vec)
            norm_vec = vec / norm if norm > 0 else vec
        elif self.embed_fn is not None:
            try:
                vec = np.array(self.embed_fn(question), dtype=np.float32)
                norm = np.linalg.norm(vec)
                norm_vec = vec / norm if norm > 0 else vec
            except Exception:
                norm_vec = None

        entry = {
            "question": question,
            "answer": answer,
            "source_urls": list(source_urls or []),
            "timestamp": time.time(),
            "embedding": norm_vec,
        }

        evicted_key = None
        with self._lock:
            if len(self._cache) >= self.max_size and key not in self._cache:
                evicted_key = min(self._cache, key=lambda k: self._cache[k]["timestamp"])
                del self._cache[evicted_key]

            self._cache[key] = entry

        if evicted_key:
            self._run_disk_step(self._delete_db_keys, [evicted_key])
        self._run_disk_step(self._save_db_entry, key, entry)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "exact_hits": self._exact_hits,
                "semantic_hits": self._semantic_hits,
                "misses": self._misses,
                "size": len(self._cache),
                "hit_rate": round(self._hits / total, 3) if total > 0 else 0.0,
                "persistent": bool(self.db_path),
            }

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._exact_hits = 0
            self._semantic_hits = 0
            self._misses = 0
        if self.db_path:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM response_cache")
                conn.commit()


ResponseCache = SemanticResponseCache

_response_cache: Optional[SemanticResponseCache] = None
_cache_lock = threading.Lock()


def get_response_cache(
    embed_fn: Optional[Callable[[str], List[float]]] = None,
    db_path: Optional[str] = None,
) -> SemanticResponseCache:
    """Returns shared SemanticResponseCache singleton backed by local SQLite persistence."""
    global _response_cache
    if db_path is None:
        import config
        db_path = str(config.PROJECT_ROOT / "data" / "response_cache.db")

    if _response_cache is None:
        with _cache_lock:
            if _response_cache is None:
                import config
                _response_cache = SemanticResponseCache(
                    similarity_threshold=getattr(config, "SEMANTIC_CACHE_THRESHOLD", 0.94),
                    embed_fn=embed_fn,
                    db_path=db_path,
                )
    elif embed_fn is not None and _response_cache.embed_fn is None:
        _response_cache.embed_fn = embed_fn

    return _response_cache
