import time
import threading
import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_LABELS = {ROLE_USER: "User", ROLE_ASSISTANT: "Assistant"}
MESSAGE_SEPARATOR = "\n\n"
ELLIPSIS = "..."


def _shorten(text, max_chars):
    """
    Description: Cuts a long text down to max_chars and adds "..." at the end.
    Inputs: text (string), max_chars (int). Reads global ELLIPSIS.
    Outputs: returns a string.
    Dependencies: none.
    Utilities: called by _make_message().
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + ELLIPSIS


def _make_message(role, text):
    """
    Description: Builds one remembered message (who said it + shortened text).
    Inputs: role (ROLE_USER or ROLE_ASSISTANT), text (string). Reads global
        config.CHAT_HISTORY_MESSAGE_MAX_CHARS.
    Outputs: returns a dict {"role": ..., "text": ...}.
    Dependencies: calls _shorten().
    Utilities: called by ChatMemory.add_exchange().
    """
    return {"role": role, "text": _shorten(text, config.CHAT_HISTORY_MESSAGE_MAX_CHARS)}


def _format_one_message(message):
    """
    Description: Writes one message as a line like "User: hello".
    Inputs: message (dict). Reads global ROLE_LABELS.
    Outputs: returns a string.
    Dependencies: none.
    Utilities: called by format_history().
    """
    return f"{ROLE_LABELS[message['role']]}: {message['text']}"


def format_history(messages):
    """
    Description: Turns a list of remembered messages into the text block the
        prompt expects. Pure logic, easy to test. An empty list gives "".
    Inputs: messages (list of dicts). Reads global MESSAGE_SEPARATOR.
    Outputs: returns a string.
    Dependencies: calls _format_one_message().
    Utilities: called by ChatMemory.get_history_text().
    """
    return MESSAGE_SEPARATOR.join(_format_one_message(message) for message in messages)


class ChatMemory:
    """
    Description: Thread-safe in-memory store of recent messages, one list
        per session id. Forgets old conversations (time limit) and the
        oldest conversation when too many are stored. All memory logic
        lives here, so a Redis version can replace it later without
        touching QueryService.
    Inputs (constructor): max_messages, ttl_seconds, max_sessions (all
        optional - they default to the config.CHAT_HISTORY_* settings).
    Utilities: used by QueryService.
    """

    def __init__(self, max_messages=None, ttl_seconds=None, max_sessions=None):
        self._max_messages = config.CHAT_HISTORY_MAX_MESSAGES if max_messages is None else max_messages
        self._ttl_seconds = config.CHAT_HISTORY_TTL_SECONDS if ttl_seconds is None else ttl_seconds
        self._max_sessions = config.CHAT_HISTORY_MAX_SESSIONS if max_sessions is None else max_sessions
        self._sessions = {}
        self._lock = threading.Lock()

    def _is_expired(self, session, now):
        """
        Description: Checks if a conversation was idle for too long.
        Inputs: session (dict), now (float). Reads self._ttl_seconds.
        Outputs: returns True/False.
        Utilities: called by get_messages() and add_exchange().
        """
        return now - session["last_used"] > self._ttl_seconds

    def _evict_oldest_session(self):
        """
        Description: Deletes the conversation that was used longest ago.
            Must be called while holding self._lock.
        Inputs: none. Reads/changes self._sessions.
        Outputs: no return value.
        Utilities: called by add_exchange().
        """
        oldest_id = min(self._sessions, key=lambda sid: self._sessions[sid]["last_used"])
        del self._sessions[oldest_id]

    def _trim(self, messages):
        """
        Description: Keeps only the newest messages.
        Inputs: messages (list). Reads self._max_messages.
        Outputs: returns a list.
        Utilities: called by add_exchange().
        """
        return messages[-self._max_messages:]

    def get_messages(self, session_id):
        """
        Description: Returns a copy of the remembered messages of one
            conversation ([] if unknown or expired).
        Inputs: session_id (string). Reads self._sessions.
        Outputs: returns a list of dicts. Deletes the session if expired.
        Dependencies: calls _is_expired().
        Utilities: called by get_history_text().
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return []
            if self._is_expired(session, time.time()):
                del self._sessions[session_id]
                return []
            return list(session["messages"])

    def get_history_text(self, session_id):
        """
        Description: Returns the conversation as one text block for the prompt.
        Inputs: session_id (string).
        Outputs: returns a string ("" if there is nothing remembered).
        Dependencies: calls get_messages(), format_history().
        Utilities: called by QueryService._get_history_text().
        """
        return format_history(self.get_messages(session_id))

    def add_exchange(self, session_id, question, answer):
        """
        Description: Remembers one question and its answer. Starts a new
            conversation if needed (making room first if the store is full).
        Inputs: session_id (string), question (string), answer (string).
            Reads self._max_sessions.
        Outputs: no return value. Changes self._sessions.
        Dependencies: calls _is_expired(), _evict_oldest_session(),
            _make_message(), _trim().
        Utilities: called by QueryService._remember().
        """
        with self._lock:
            now = time.time()
            session = self._sessions.get(session_id)
            if session is None or self._is_expired(session, now):
                if session_id not in self._sessions and len(self._sessions) >= self._max_sessions:
                    self._evict_oldest_session()
                session = {"messages": [], "last_used": now}
                self._sessions[session_id] = session

            session["messages"].append(_make_message(ROLE_USER, question))
            session["messages"].append(_make_message(ROLE_ASSISTANT, answer))
            session["messages"] = self._trim(session["messages"])
            session["last_used"] = now

    def clear(self, session_id):
        """
        Description: Forgets one conversation (e.g. a "new chat" button later).
        Inputs: session_id (string).
        Outputs: no return value.
        Utilities: not used yet - ready for the UI.
        """
        with self._lock:
            self._sessions.pop(session_id, None)


# One shared instance for the whole app.
_chat_memory = ChatMemory()


def get_chat_memory():
    """
    Description: Returns the shared ChatMemory instance.
    Inputs: none.
    Outputs: returns the ChatMemory singleton.
    Dependencies: none.
    Utilities: called by backend.service_factory.build_query_service().
    """
    return _chat_memory