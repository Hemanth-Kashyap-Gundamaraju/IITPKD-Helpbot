import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class QueryLogger:
    """Thread-safe SQLite logger tracking queries, source URLs, latency, cache hits, and user feedback."""

    def __init__(self, db_path: str = "analytics.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    question TEXT,
                    answer TEXT,
                    source_urls TEXT,
                    response_time_ms REAL,
                    cache_hit BOOLEAN,
                    platform TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER,
                    rating INTEGER NOT NULL,
                    comment TEXT DEFAULT '',
                    platform TEXT DEFAULT 'unknown',
                    timestamp TEXT
                )
                """
            )
            conn.commit()

    def log_query(
        self,
        question: str,
        answer: str,
        source_urls: Optional[List[str]] = None,
        response_time_ms: float = 0.0,
        cache_hit: bool = False,
        platform: str = "unknown",
    ) -> int:
        if source_urls is None:
            source_urls = []

        timestamp = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(self.db_path, timeout=5) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO queries
                (timestamp, question, answer, source_urls, response_time_ms, cache_hit, platform)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    question,
                    answer,
                    json.dumps(source_urls),
                    response_time_ms,
                    cache_hit,
                    platform,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def log_feedback(
        self,
        query_id: Optional[int],
        rating: int,
        comment: str = "",
        platform: str = "unknown",
    ):
        timestamp = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path, timeout=5) as conn:
            conn.execute(
                """
                INSERT INTO feedback (query_id, rating, comment, platform, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (query_id, rating, comment, platform, timestamp),
            )
            conn.commit()

    def get_recent_queries(self, limit: int = 50) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM queries ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            try:
                item["source_urls"] = json.loads(item.get("source_urls") or "[]")
            except Exception:
                item["source_urls"] = []
            results.append(item)
        return results

    def get_stats(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            total_queries = conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
            total_cache_hits = conn.execute(
                "SELECT COUNT(*) FROM queries WHERE cache_hit = 1"
            ).fetchone()[0]
            avg_response_time = (
                conn.execute("SELECT AVG(response_time_ms) FROM queries").fetchone()[0] or 0.0
            )
            pos_feedback = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE rating > 0"
            ).fetchone()[0]
            neg_feedback = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE rating < 0"
            ).fetchone()[0]

        return {
            "total_queries": total_queries,
            "total_cache_hits": total_cache_hits,
            "hit_rate": round(total_cache_hits / total_queries, 3) if total_queries > 0 else 0.0,
            "avg_response_time_ms": round(avg_response_time, 2),
            "feedback_positive": pos_feedback,
            "feedback_negative": neg_feedback,
        }


_query_logger = QueryLogger()


def get_query_logger() -> QueryLogger:
    return _query_logger
