import sqlite3
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest

import backend.pipeline as pipeline_module
import asgi
from backend.pipeline import HelpbotPipeline
from backend.utils.analytics import QueryLogger
from backend.utils.moodle import MoodleClient, MoodleServiceError, MoodleTokenStore
from backend.utils.rate_limiter import SlidingWindowRateLimiter


def test_moodle_tokens_are_encrypted_and_scoped_to_user(tmp_path):
    key = Fernet.generate_key().decode("ascii")
    store = MoodleTokenStore(tmp_path / "users.db", key)

    store.save("student-1", "private-moodle-token", "student1")

    saved = sqlite3.connect(store.db_path).execute(
        "SELECT encrypted_token FROM moodle_tokens WHERE user_id = ?",
        ("student-1",),
    ).fetchone()[0]
    assert b"private-moodle-token" not in saved
    assert store.get("student-1") == {
        "token": "private-moodle-token",
        "username": "student1",
    }
    assert store.get("student-2") is None

    store.delete("student-1")
    assert store.get("student-1") is None


def test_moodle_study_context_excludes_graded_activities():
    responses = [
        {"userid": 42, "username": "student1", "fullname": "Student One"},
        [{"id": 7, "fullname": "Linear Algebra"}],
        [{
            "section": 1,
            "name": "Eigenvalues",
            "modules": [
                {
                    "modname": "assign",
                    "name": "Eigenvalue assignment",
                    "description": "Submit a complete solution",
                },
                {
                    "modname": "page",
                    "name": "Lecture notes",
                    "description": "<p>Eigenvalues describe linear transformations.</p>",
                    "contents": [],
                },
                {
                    "modname": "quiz",
                    "name": "Eigenvalue quiz",
                    "description": "Graded question",
                },
            ],
        }],
    ]
    calls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def post(url, data, timeout, allow_redirects):
        assert allow_redirects is False
        calls.append((url, data, timeout))
        return Response(responses.pop(0))

    client = MoodleClient("https://moodle.example.edu", post=post)
    context, sources = client.get_study_context("student-token", "Explain eigenvalues")

    assert "Eigenvalues describe linear transformations." in context
    assert "Submit a complete solution" not in context
    assert "Graded question" not in context
    assert sources == ["https://moodle.example.edu/course/view.php?id=7#section-1"]
    assert all(call[1]["wstoken"] == "student-token" for call in calls)
    assert all("wstoken" not in call[0] for call in calls)


def test_moodle_reads_same_site_text_resources_with_token_in_query():
    responses = [
        {"userid": 42, "username": "student1"},
        [{"id": 7, "fullname": "Physics"}],
        [{
            "section": 1,
            "name": "Week 1",
            "modules": [{
                "modname": "resource",
                "name": "Lecture",
                "description": "",
                "contents": [{
                    "type": "file",
                    "filename": "lecture.txt",
                    "fileurl": "https://moodle.example.edu/pluginfile.php/7/lecture.txt",
                    "filesize": 80,
                }],
            }],
        }],
    ]

    class PostResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    class FileResponse:
        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            assert chunk_size > 0
            yield b"Quantum mechanics describes physical systems."

        def close(self):
            pass

    requested_urls = []

    def get(url, timeout, stream, allow_redirects):
        assert timeout > 0
        assert stream is True
        assert allow_redirects is False
        requested_urls.append(url)
        return FileResponse()

    client = MoodleClient(
        "https://moodle.example.edu",
        post=lambda *_args, **_kwargs: PostResponse(responses.pop(0)),
        get=get,
    )
    context, sources = client.get_study_context("student-token", "Explain quantum mechanics")

    assert "Quantum mechanics describes physical systems." in context
    assert parse_qs(urlsplit(requested_urls[0]).query)["token"] == ["student-token"]
    assert sources == ["https://moodle.example.edu/course/view.php?id=7#section-1"]


def test_moodle_rejects_external_course_file_urls():
    client = MoodleClient("https://moodle.example.edu")
    with pytest.raises(MoodleServiceError, match="unsupported course file URL"):
        client._read_course_file(
            "student-token",
            {
                "filename": "lecture.txt",
                "fileurl": "https://attacker.example/file.txt",
                "filesize": 10,
            },
        )


def test_personal_moodle_context_bypasses_cache_and_adds_study_policy(tmp_path, monkeypatch):
    class TrackingCache:
        def __init__(self):
            self.get_calls = 0
            self.put_calls = 0

        def get_with_meta(self, _query):
            self.get_calls += 1
            return None

        def put(self, *_args, **_kwargs):
            self.put_calls += 1

    class CapturingLLM:
        def __init__(self):
            self.prompt = ""

        def invoke(self, prompt):
            self.prompt = prompt
            return SimpleNamespace(content="Let's work through the concept together.")

    cache = TrackingCache()
    llm = CapturingLLM()
    monkeypatch.setattr(pipeline_module, "retrieve_hybrid_docs", lambda *_args: [])
    pipeline = HelpbotPipeline(
        retriever=SimpleNamespace(invoke=lambda _query: []),
        llm=llm,
        fallback_llm=llm,
        cache=cache,
        logger=QueryLogger(db_path=str(tmp_path / "analytics.db")),
        enable_web_fallback=False,
    )

    result = pipeline.run(
        "Help me understand this",
        session_id="moodle-test",
        additional_context="Course: Linear Algebra\nContent: Eigenvectors",
        additional_sources=["https://moodle.example.edu/course/view.php?id=7"],
        use_personal_context=True,
    )

    assert result["answer"] == "Let's work through the concept together."
    assert result["sources"] == ["https://moodle.example.edu/course/view.php?id=7"]
    assert "Do not provide complete answers to graded assignments" in llm.prompt
    assert "Eigenvectors" in llm.prompt
    assert cache.get_calls == 0
    assert cache.put_calls == 0

    pipeline.run(
        "Can you solve my graded assignment?",
        session_id="regular-test",
    )
    assert "For graded assignments, quizzes, and exams" in llm.prompt


def test_moodle_routes_require_login_and_pass_student_context(monkeypatch, tmp_path):
    user = {"user_id": "student-1", "email": "student@smail.iitpkd.ac.in", "name": "Student"}
    linked_tokens = {}
    captured_chat = {}

    class TokenStore:
        def save(self, user_id, token, username):
            linked_tokens[user_id] = {"token": token, "username": username}

        def get(self, user_id):
            return linked_tokens.get(user_id)

        def delete(self, user_id):
            linked_tokens.pop(user_id, None)

    class FakePipeline:
        async def arun(self, question, **kwargs):
            captured_chat.update(kwargs)
            captured_chat["question"] = question
            return {"answer": "Study guidance", "sources": [], "cached": False}

    monkeypatch.setattr(asgi.config, "MOODLE_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(asgi.config, "AUTH_DB_PATH", str(tmp_path / "users.db"))
    monkeypatch.setattr(asgi, "get_moodle_token_store", lambda: TokenStore())
    monkeypatch.setattr(
        asgi,
        "MoodleClient",
        lambda: SimpleNamespace(
            verify_token=lambda _token: {"username": "student1", "fullname": "Student One"},
            get_study_context=lambda _token, _question: (
                "Course: Linear Algebra\nContent: Eigenvectors",
                ["https://lms.iitpkd.ac.in/course/view.php?id=7"],
            ),
        ),
    )
    monkeypatch.setattr(asgi, "_get_current_user", lambda _request: None)
    client = TestClient(asgi.app)
    assert client.post("/moodle/connect", json={"token": "token"}).status_code == 401
    assert client.post(
        "/chat",
        json={"message": "Explain eigenvectors", "use_moodle": True},
    ).status_code == 401

    monkeypatch.setattr(asgi, "_get_current_user", lambda _request: user)
    monkeypatch.setattr(asgi, "get_pipeline", lambda: FakePipeline())
    monkeypatch.setattr(
        asgi,
        "rate_limiter",
        SlidingWindowRateLimiter(max_requests=10, window_seconds=60),
    )
    connected = client.post("/moodle/connect", json={"token": "student-token"})
    assert connected.status_code == 200
    assert connected.json() == {"connected": True, "username": "student1"}
    assert client.get("/moodle/status").json() == {
        "enabled": True,
        "connected": True,
        "username": "student1",
    }

    response = client.post(
        "/chat",
        json={
            "message": "Explain eigenvectors",
            "session_id": "student-session",
            "use_moodle": True,
        },
    )
    assert response.status_code == 200, response.text
    assert captured_chat["session_id"] == "web:student-1:student-session"
    assert captured_chat["additional_context"].endswith("Eigenvectors")
    assert captured_chat["use_personal_context"] is True
    assert captured_chat["additional_sources"] == [
        "https://lms.iitpkd.ac.in/course/view.php?id=7"
    ]

    assert client.post("/moodle/disconnect").json() == {"connected": False}
    assert client.get("/moodle/status").json()["connected"] is False
