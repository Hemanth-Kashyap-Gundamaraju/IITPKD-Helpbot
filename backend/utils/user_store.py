import hashlib
import secrets
import sqlite3
import threading
import time
from pathlib import Path

import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
USERS_TABLE = "users"
TOKENS_TABLE = "login_tokens"
TOKEN_BYTES = 32
DB_TIMEOUT_SECONDS = 5

CREATE_USERS_SQL = f"""
CREATE TABLE IF NOT EXISTS {USERS_TABLE} (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    name TEXT DEFAULT '',
    created_at REAL NOT NULL,
    last_login_at REAL NOT NULL
)
"""
CREATE_TOKENS_SQL = f"""
CREATE TABLE IF NOT EXISTS {TOKENS_TABLE} (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    expires_at REAL NOT NULL
)
"""
SAVE_USER_SQL = f"""
INSERT INTO {USERS_TABLE} (user_id, email, name, created_at, last_login_at)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(user_id) DO UPDATE SET
    email = excluded.email,
    name = excluded.name,
    last_login_at = excluded.last_login_at
"""
SAVE_TOKEN_SQL = f"INSERT INTO {TOKENS_TABLE} (token_hash, user_id, expires_at) VALUES (?, ?, ?)"
FIND_USER_SQL = f"""
SELECT u.user_id, u.email, u.name
FROM {TOKENS_TABLE} t JOIN {USERS_TABLE} u ON u.user_id = t.user_id
WHERE t.token_hash = ? AND t.expires_at > ?
"""
DELETE_TOKEN_SQL = f"DELETE FROM {TOKENS_TABLE} WHERE token_hash = ?"
DELETE_EXPIRED_SQL = f"DELETE FROM {TOKENS_TABLE} WHERE expires_at <= ?"


def _now():
    """
    Description: Gives the current time in seconds.
    Inputs: none.
    Outputs: returns a float.
    Dependencies: uses time.time().
    Utilities: called by UserStore methods.
    """
    return time.time()


def _hash_token(token):
    """
    Description: Turns a login ticket into a fixed code. Only the code is
        saved in the database, never the ticket itself.
    Inputs: token (string).
    Outputs: returns a string.
    Dependencies: uses hashlib.sha256.
    Utilities: called by UserStore methods.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_token():
    """
    Description: Makes a long random login ticket that cannot be guessed.
    Inputs: none. Reads global TOKEN_BYTES.
    Outputs: returns a string.
    Dependencies: uses secrets.token_urlsafe().
    Utilities: called by UserStore.create_login_token().
    """
    return secrets.token_urlsafe(TOKEN_BYTES)


class UserStore:
    """
    Description: Saves users and their login tickets in SQLite.
    Inputs (constructor): db_path, ttl_seconds (both optional - they default
        to config.AUTH_DB_PATH and config.AUTH_TOKEN_TTL_SECONDS).
    Utilities: used by asgi.py through get_user_store().
    """

    def __init__(self, db_path=None, ttl_seconds=None):
        self.db_path = db_path or config.AUTH_DB_PATH
        self.ttl_seconds = config.AUTH_TOKEN_TTL_SECONDS if ttl_seconds is None else ttl_seconds
        self._init_db()

    def _execute(self, sql, params=()):
        """
        Description: Runs one SQL command, saves it, and closes the connection.
        Inputs: sql (string), params (tuple). Reads global DB_TIMEOUT_SECONDS.
        Outputs: returns a list of rows ([] if the command returns none).
        Dependencies: uses sqlite3.
        Utilities: called by every method below.
        """
        connection = sqlite3.connect(self.db_path, timeout=DB_TIMEOUT_SECONDS)
        try:
            rows = connection.execute(sql, params).fetchall()
            connection.commit()
            return rows
        finally:
            connection.close()

    def _init_db(self):
        """
        Description: Makes the folder and the two tables if they do not exist.
        Inputs: none. Reads globals CREATE_USERS_SQL, CREATE_TOKENS_SQL.
        Outputs: no return value.
        Dependencies: calls _execute().
        Utilities: called by __init__().
        """
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._execute(CREATE_USERS_SQL)
        self._execute(CREATE_TOKENS_SQL)

    def save_user(self, user_id, email, name):
        """
        Description: Adds a user, or updates the email and name of a user
            who logged in before.
        Inputs: user_id, email, name (strings). Reads global SAVE_USER_SQL.
        Outputs: no return value.
        Dependencies: calls _execute(), _now().
        Utilities: called by asgi.auth_google().
        """
        now = _now()
        self._execute(SAVE_USER_SQL, (user_id, email, name, now, now))

    def delete_expired_tokens(self):
        """
        Description: Removes login tickets that ran out of time.
        Inputs: none. Reads global DELETE_EXPIRED_SQL.
        Outputs: no return value.
        Dependencies: calls _execute(), _now().
        Utilities: called by create_login_token().
        """
        self._execute(DELETE_EXPIRED_SQL, (_now(),))

    def create_login_token(self, user_id):
        """
        Description: Makes a new login ticket for a user and saves its hash.
        Inputs: user_id (string). Reads global SAVE_TOKEN_SQL.
        Outputs: returns the ticket (string). Give it to the browser as a cookie.
        Dependencies: calls delete_expired_tokens(), _new_token(),
            _hash_token(), _execute(), _now().
        Utilities: called by asgi.auth_google().
        """
        self.delete_expired_tokens()
        token = _new_token()
        self._execute(SAVE_TOKEN_SQL, (_hash_token(token), user_id, _now() + self.ttl_seconds))
        return token

    def get_user_by_token(self, token):
        """
        Description: Finds the user that owns a valid, not expired ticket.
        Inputs: token (string or None). Reads global FIND_USER_SQL.
        Outputs: returns a dict {user_id, email, name}, or None.
        Dependencies: calls _hash_token(), _execute(), _now().
        Utilities: called by asgi._get_current_user().
        """
        if not token:
            return None
        rows = self._execute(FIND_USER_SQL, (_hash_token(token), _now()))
        if not rows:
            return None
        user_id, email, name = rows[0]
        return {"user_id": user_id, "email": email, "name": name}

    def delete_token(self, token):
        """
        Description: Removes one login ticket (this is what "sign out" does).
        Inputs: token (string or None). Reads global DELETE_TOKEN_SQL.
        Outputs: no return value.
        Dependencies: calls _hash_token(), _execute().
        Utilities: called by asgi.auth_logout().
        """
        if token:
            self._execute(DELETE_TOKEN_SQL, (_hash_token(token),))


_user_store = None
_user_store_lock = threading.Lock()


def get_user_store():
    """
    Description: Returns the one shared UserStore. It is created on first use,
        so importing this file never touches the disk.
    Inputs: none.
    Outputs: returns a UserStore.
    Dependencies: none.
    Utilities: called by asgi.py.
    """
    global _user_store
    if _user_store is None:
        with _user_store_lock:
            if _user_store is None:
                _user_store = UserStore()
    return _user_store