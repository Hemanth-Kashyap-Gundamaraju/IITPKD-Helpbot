"""
Description: Unit tests for backend.utils.user_store, using a temporary
    database file, so no real data is touched.
"""
import sqlite3
from backend.utils.user_store import UserStore

USER_ID = "g_123"
EMAIL = "student@smail.iitpkd.ac.in"


def _make_store(tmp_path, ttl_seconds=3600):
    return UserStore(db_path=str(tmp_path / "users.db"), ttl_seconds=ttl_seconds)


def test_login_token_finds_the_user(tmp_path):
    store = _make_store(tmp_path)
    store.save_user(USER_ID, EMAIL, "Student")
    user = store.get_user_by_token(store.create_login_token(USER_ID))
    assert user == {"user_id": USER_ID, "email": EMAIL, "name": "Student"}


def test_missing_or_unknown_token_gives_none(tmp_path):
    store = _make_store(tmp_path)
    assert store.get_user_by_token(None) is None
    assert store.get_user_by_token("not-a-real-token") is None


def test_expired_token_gives_none(tmp_path):
    store = _make_store(tmp_path, ttl_seconds=-1)
    store.save_user(USER_ID, EMAIL, "Student")
    assert store.get_user_by_token(store.create_login_token(USER_ID)) is None


def test_deleted_token_stops_working(tmp_path):
    store = _make_store(tmp_path)
    store.save_user(USER_ID, EMAIL, "Student")
    token = store.create_login_token(USER_ID)
    store.delete_token(token)
    assert store.get_user_by_token(token) is None


def test_saving_the_same_user_again_updates_the_name(tmp_path):
    store = _make_store(tmp_path)
    store.save_user(USER_ID, EMAIL, "Old Name")
    store.save_user(USER_ID, EMAIL, "New Name")
    assert store.get_user_by_token(store.create_login_token(USER_ID))["name"] == "New Name"


def test_token_is_not_saved_as_plain_text(tmp_path):
    store = _make_store(tmp_path)
    store.save_user(USER_ID, EMAIL, "Student")
    token = store.create_login_token(USER_ID)
    saved = sqlite3.connect(store.db_path).execute("SELECT token_hash FROM login_tokens").fetchall()
    assert all(token not in row[0] for row in saved)