import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class ConversationBufferSummary:
    """
    Hybrid short-term / long-term conversational memory for one session.
    Keeps the most recent turns verbatim and compresses older turns into
    a rolling summary once the window grows past `max_recent_turns`.
    """

    def __init__(
        self,
        max_recent_turns: int = 4,
        summarizer_fn: Optional[Callable[[str, List[Tuple[str, str]]], str]] = None,
        max_message_chars: Optional[int] = None,
    ):
        self.max_recent_turns = max_recent_turns
        self.summarizer_fn = summarizer_fn
        self.max_message_chars = max_message_chars
        self.summary: str = ""
        self.recent_turns: List[Tuple[str, str]] = []

    def _clip(self, text: str) -> str:
        clean = text.strip()
        if self.max_message_chars and len(clean) > self.max_message_chars:
            return clean[: self.max_message_chars].rstrip() + "..."
        return clean

    def add_turn(self, user_msg: str, assistant_msg: str):
        self.recent_turns.append((self._clip(user_msg), self._clip(assistant_msg)))
        if len(self.recent_turns) > self.max_recent_turns:
            overflow = self.recent_turns[:-self.max_recent_turns]
            self.recent_turns = self.recent_turns[-self.max_recent_turns:]
            self._compress_overflow(overflow)

    def _compress_overflow(self, overflow: List[Tuple[str, str]]):
        if self.summarizer_fn is not None:
            try:
                updated = self.summarizer_fn(self.summary, overflow)
                if updated and updated.strip():
                    self.summary = updated.strip()
                    return
            except Exception:
                pass

        parts = [self.summary] if self.summary else []
        for u, a in overflow:
            short_a = a[:400].replace("\n", " ")
            parts.append(f"Q: {u} -> A: {short_a}")
        joined = " | ".join(parts)
        if len(joined) > 1500:
            joined = "..." + joined[-1497:]
        self.summary = joined

    def format_history(self) -> str:
        blocks = []
        if self.summary:
            blocks.append(f"Earlier conversation summary:\n{self.summary}")
        if self.recent_turns:
            turns_text = "\n".join(
                f"User: {u}\nAssistant: {a}" for u, a in self.recent_turns
            )
            blocks.append(f"Recent turns:\n{turns_text}")
        return "\n\n".join(blocks)

    def clear(self):
        self.summary = ""
        self.recent_turns.clear()


class SessionMemoryManager:
    """
    Thread-safe store of per-session conversation memories with TTL expiry
    and bounded LRU session eviction across web, API, and WhatsApp.
    """

    def __init__(
        self,
        max_recent_turns: int = 4,
        summarizer_fn: Optional[Callable[[str, List[Tuple[str, str]]], str]] = None,
        ttl_seconds: Optional[int] = None,
        max_sessions: Optional[int] = None,
        max_message_chars: Optional[int] = None,
    ):
        import config

        self.max_recent_turns = max_recent_turns
        self.summarizer_fn = summarizer_fn
        self.ttl_seconds = (
            getattr(config, "CHAT_HISTORY_TTL_SECONDS", 1800)
            if ttl_seconds is None
            else ttl_seconds
        )
        self.max_sessions = (
            getattr(config, "CHAT_HISTORY_MAX_SESSIONS", 1000)
            if max_sessions is None
            else max_sessions
        )
        self.max_message_chars = max_message_chars
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _is_expired(self, entry: Dict[str, Any], now: float) -> bool:
        return (now - entry["last_used"]) > self.ttl_seconds

    def _evict_oldest_locked(self):
        oldest_sid = min(self._sessions, key=lambda sid: self._sessions[sid]["last_used"])
        del self._sessions[oldest_sid]

    def _get_or_create_locked(self, session_id: str, now: float) -> ConversationBufferSummary:
        entry = self._sessions.get(session_id)
        if entry is None or self._is_expired(entry, now):
            if session_id not in self._sessions and len(self._sessions) >= self.max_sessions:
                self._evict_oldest_locked()
            entry = {
                "mem": ConversationBufferSummary(
                    max_recent_turns=self.max_recent_turns,
                    summarizer_fn=self.summarizer_fn,
                    max_message_chars=self.max_message_chars,
                ),
                "last_used": now,
            }
            self._sessions[session_id] = entry
        else:
            entry["last_used"] = now
        return entry["mem"]

    def get_history(self, session_id: str) -> str:
        if not session_id:
            return ""
        now = time.time()
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                return ""
            if self._is_expired(entry, now):
                del self._sessions[session_id]
                return ""
            entry["last_used"] = now
            return entry["mem"].format_history()

    def add_turn(self, session_id: str, user_msg: str, assistant_msg: str):
        if not session_id:
            return
        now = time.time()
        with self._lock:
            mem = self._get_or_create_locked(session_id, now)
        # Compress outside the global lock if summarizer calls network
        mem.add_turn(user_msg, assistant_msg)

    def clear_session(self, session_id: str):
        with self._lock:
            entry = self._sessions.pop(session_id, None)
            if entry is not None:
                entry["mem"].clear()


def build_llm_summarizer(llm) -> Callable[[str, List[Tuple[str, str]]], str]:
    """Creates a lightweight summary updater backed by any LangChain chat model."""
    from backend.utils.response_utils import clean_llm_response

    def summarize(current_summary: str, overflow_turns: List[Tuple[str, str]]) -> str:
        turns_str = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in overflow_turns)
        prompt = (
            "Update the concise conversation summary below by incorporating the new turns. "
            "Preserve key entities (names, branches, dates, bus routes) in 2-4 sentences.\n\n"
            f"Current summary:\n{current_summary or 'None'}\n\n"
            f"New turns:\n{turns_str}\n\n"
            "Updated summary:"
        )
        res = llm.invoke(prompt)
        return clean_llm_response(res)

    return summarize


build_groq_summarizer = build_llm_summarizer
