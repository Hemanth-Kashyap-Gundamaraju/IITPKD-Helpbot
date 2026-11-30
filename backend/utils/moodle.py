from io import BytesIO
import re
import sqlite3
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from cryptography.fernet import Fernet, InvalidToken
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

import config

MOODLE_TOKENS_TABLE = "moodle_tokens"
MOODLE_TOKEN_UPSERT_SQL = f"""
INSERT INTO {MOODLE_TOKENS_TABLE} (user_id, encrypted_token, username)
VALUES (?, ?, ?)
ON CONFLICT(user_id) DO UPDATE SET
    encrypted_token = excluded.encrypted_token,
    username = excluded.username
"""
MOODLE_TOKEN_SELECT_SQL = (
    f"SELECT encrypted_token, username FROM {MOODLE_TOKENS_TABLE} WHERE user_id = ?"
)
MOODLE_TOKEN_DELETE_SQL = f"DELETE FROM {MOODLE_TOKENS_TABLE} WHERE user_id = ?"
MOODLE_TOKEN_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {MOODLE_TOKENS_TABLE} (
    user_id TEXT PRIMARY KEY,
    encrypted_token BLOB NOT NULL,
    username TEXT NOT NULL
)
"""
ASSIGNMENT_MODULES = {"assign", "quiz", "workshop"}
MAX_COURSES = 50
MAX_MATERIALS = 5
MAX_MATERIAL_CHARS = 3000
MAX_CONTEXT_CHARS = 12000
MAX_FILE_DOWNLOADS = 5
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_PDF_PAGES = 20
TEXT_FILE_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".csv"}


class MoodleServiceError(Exception):
    """Raised when Moodle rejects a request or cannot be reached."""


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        text = data.strip()
        if text:
            self.parts.append(text)


def _strip_html(value):
    parser = _TextExtractor()
    parser.feed(value or "")
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


class MoodleTokenStore:
    """Stores each student's Moodle token encrypted in the existing user database."""

    def __init__(self, db_path=None, encryption_key=None):
        key = encryption_key if encryption_key is not None else config.MOODLE_TOKEN_ENCRYPTION_KEY
        if not key:
            raise ValueError("MOODLE_TOKEN_ENCRYPTION_KEY is required")
        try:
            self._cipher = Fernet(key.encode("ascii"))
        except (ValueError, UnicodeEncodeError) as error:
            raise ValueError("MOODLE_TOKEN_ENCRYPTION_KEY must be a valid Fernet key") from error
        self.db_path = db_path or config.AUTH_DB_PATH
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path, timeout=5) as connection:
            connection.execute(MOODLE_TOKEN_TABLE_SQL)
            connection.commit()

    def save(self, user_id, token, username):
        encrypted = self._cipher.encrypt(token.encode("utf-8"))
        with sqlite3.connect(self.db_path, timeout=5) as connection:
            connection.execute(MOODLE_TOKEN_UPSERT_SQL, (user_id, encrypted, username))
            connection.commit()

    def get(self, user_id):
        with sqlite3.connect(self.db_path, timeout=5) as connection:
            row = connection.execute(MOODLE_TOKEN_SELECT_SQL, (user_id,)).fetchone()
        if not row:
            return None
        try:
            token = self._cipher.decrypt(row[0]).decode("utf-8")
        except (InvalidToken, UnicodeDecodeError) as error:
            raise ValueError("Stored Moodle token could not be decrypted") from error
        return {"token": token, "username": row[1]}

    def delete(self, user_id):
        with sqlite3.connect(self.db_path, timeout=5) as connection:
            connection.execute(MOODLE_TOKEN_DELETE_SQL, (user_id,))
            connection.commit()


class MoodleClient:
    """Read-only Moodle Web Services client for one student's token."""

    def __init__(self, base_url=None, timeout=None, post=None, get=None):
        self.base_url = (base_url or config.MOODLE_BASE_URL).rstrip("/")
        self.timeout = timeout or config.MOODLE_REQUEST_TIMEOUT_SECONDS
        self._post = post or requests.post
        self._get = get or requests.get

    def _call(self, token, function, **params):
        data = {
            "wstoken": token,
            "wsfunction": function,
            "moodlewsrestformat": "json",
            **params,
        }
        try:
            response = self._post(
                urljoin(self.base_url + "/", "webservice/rest/server.php"),
                data=data,
                timeout=self.timeout,
                allow_redirects=False,
            )
            if getattr(response, "is_redirect", False):
                raise MoodleServiceError("Moodle redirected a Web Services request.")
            response.raise_for_status()
            payload = response.json()
        except MoodleServiceError:
            raise
        except (requests.RequestException, ValueError) as error:
            raise MoodleServiceError("Could not reach Moodle. Please try again.") from error
        if isinstance(payload, dict) and (payload.get("exception") or payload.get("errorcode")):
            raise MoodleServiceError("Moodle rejected the request. Check the token and enabled service.")
        return payload

    def _read_course_file(self, token, item):
        filename = str(item.get("filename") or "")
        extension = Path(filename).suffix.lower()
        if extension not in TEXT_FILE_EXTENSIONS | {".pdf"}:
            return ""
        if item.get("isexternalfile") or int(item.get("filesize") or 0) > MAX_FILE_BYTES:
            return ""

        file_url = str(item.get("fileurl") or "")
        target = urlsplit(file_url)
        origin = urlsplit(self.base_url)
        if (
            target.scheme != origin.scheme
            or target.netloc.lower() != origin.netloc.lower()
            or target.username
            or target.password
        ):
            raise MoodleServiceError("Moodle returned an unsupported course file URL.")
        query = [
            (key, value)
            for key, value in parse_qsl(target.query, keep_blank_values=True)
            if key.lower() not in {"token", "wstoken"}
        ]
        authenticated_url = urlunsplit(
            target._replace(query=urlencode(query + [("token", token)]))
        )

        try:
            response = self._get(
                authenticated_url,
                timeout=self.timeout,
                stream=True,
                allow_redirects=False,
            )
            if getattr(response, "is_redirect", False):
                raise MoodleServiceError("Moodle redirected a course file request.")
            response.raise_for_status()
            chunks = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=65536):
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_BYTES:
                    return ""
                chunks.append(chunk)
        except MoodleServiceError:
            raise
        except requests.RequestException:
            raise MoodleServiceError("Could not retrieve a Moodle course file.") from None
        finally:
            if "response" in locals():
                response.close()

        raw_file = b"".join(chunks)
        if extension == ".pdf":
            try:
                reader = PdfReader(BytesIO(raw_file))
                text = " ".join(
                    page.extract_text() or "" for page in reader.pages[:MAX_PDF_PAGES]
                )
            except (PdfReadError, PdfStreamError, OSError) as error:
                raise MoodleServiceError("Moodle returned an unreadable course PDF.") from error
        else:
            text = raw_file.decode("utf-8", errors="replace")
            if extension in {".html", ".htm"}:
                text = _strip_html(text)
        return re.sub(r"\s+", " ", text).strip()

    def verify_token(self, token):
        site = self._call(token, "core_webservice_get_site_info")
        if not isinstance(site, dict) or not site.get("userid") or not site.get("username"):
            raise MoodleServiceError("Moodle returned an invalid account response.")
        return {"username": str(site["username"]), "fullname": str(site.get("fullname") or "")}

    def get_study_context(self, token, question):
        site = self._call(token, "core_webservice_get_site_info")
        user_id = site.get("userid") if isinstance(site, dict) else None
        if not user_id:
            raise MoodleServiceError("Moodle returned an invalid account response.")
        courses = self._call(
            token, "core_enrol_get_users_courses", userid=int(user_id)
        )
        if not isinstance(courses, list):
            raise MoodleServiceError("Moodle returned an invalid course list.")

        query_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
        ranked = []
        file_downloads = 0
        for course in courses[:MAX_COURSES]:
            course_id = course.get("id")
            if not course_id:
                continue
            sections = self._call(
                token, "core_course_get_contents", courseid=int(course_id)
            )
            if not isinstance(sections, list):
                continue
            for section in sections:
                section_name = _strip_html(section.get("name", ""))
                for module in section.get("modules", []):
                    if module.get("modname") in ASSIGNMENT_MODULES:
                        continue
                    pieces = [
                        _strip_html(course.get("fullname") or course.get("shortname", "")),
                        section_name,
                        _strip_html(module.get("name", "")),
                        _strip_html(module.get("description", "")),
                    ]
                    pieces.extend(
                        _strip_html(item.get("content", ""))
                        for item in module.get("contents", [])
                        if item.get("type") == "content"
                    )
                    text = " ".join(piece for piece in pieces if piece)
                    for item in module.get("contents", []):
                        if file_downloads >= MAX_FILE_DOWNLOADS:
                            break
                        if item.get("type") != "file":
                            continue
                        file_downloads += 1
                        file_text = self._read_course_file(token, item)
                        if file_text:
                            text = f"{text} {file_text}".strip()
                    if not text:
                        continue
                    text = text[:MAX_MATERIAL_CHARS]
                    score = len(query_terms.intersection(set(re.findall(r"[a-z0-9]+", text.lower()))))
                    if score == 0:
                        continue
                    section_number = section.get("section", 0)
                    source = (
                        f"{self.base_url}/course/view.php?id={int(course_id)}"
                        f"#section-{int(section_number)}"
                    )
                    ranked.append(
                        (
                            score,
                            f"Course: {course.get('fullname', course.get('shortname', 'Course'))}\n"
                            f"Section: {section_name or 'Course materials'}\n"
                            f"Material: {module.get('name', 'Course material')}\n"
                            f"Content: {text}\nSource: {source}",
                            source,
                        )
                    )

        ranked.sort(key=lambda item: item[0], reverse=True)
        selected = ranked[:MAX_MATERIALS]
        context_parts = []
        sources = []
        for _, context, source in selected:
            if sum(map(len, context_parts)) + len(context) > MAX_CONTEXT_CHARS:
                break
            context_parts.append(context)
            if source not in sources:
                sources.append(source)
        return "\n\n---\n\n".join(context_parts), sources


_moodle_token_store = None


def get_moodle_token_store():
    global _moodle_token_store
    if _moodle_token_store is None:
        _moodle_token_store = MoodleTokenStore()
    return _moodle_token_store
