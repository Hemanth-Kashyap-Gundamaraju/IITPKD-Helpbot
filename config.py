"""
Description: Central settings file for the whole project. Every value here
    comes from an environment variable (set in .env locally, or in the
    Render dashboard in production), with a sensible default for local dev.
    This is the ONLY file that should call os.getenv() - every other module
    imports the finished values from here instead of reading the
    environment directly.
Inputs: none (this file has no functions - it runs once on import).
Outputs: none.
Dependencies: python-dotenv (to load the .env file).
Utilities: imported by every other module in the project (scraper.py,
    vector_store.py, chain_builder.py, time_utils.py, cli.py, asgi.py, etc).
"""

from pathlib import Path
from dotenv import load_dotenv

import os

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# User agents (used both for the general HTTP client and the scraper)
# ---------------------------------------------------------------------------
DEFAULT_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chatbot/1.0"
USER_AGENT = os.getenv("USER_AGENT", DEFAULT_USER_AGENT)
os.environ.setdefault("USER_AGENT", USER_AGENT)

DEFAULT_SCRAPER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
)

# ---------------------------------------------------------------------------
# Scraper settings
# ---------------------------------------------------------------------------
DEFAULT_SCRAPER_BASE_URL = "https://iitpkd.ac.in/"

SCRAPER_BASE_URL = os.getenv("SCRAPER_BASE_URL", DEFAULT_SCRAPER_BASE_URL)
SCRAPER_DISCOVERY_MAX_PAGES = int(os.getenv("SCRAPER_DISCOVERY_MAX_PAGES", "25"))
SCRAPER_TARGET_MAX_PAGES = int(os.getenv("SCRAPER_TARGET_MAX_PAGES", "100"))
SCRAPER_REQUEST_TIMEOUT = int(os.getenv("SCRAPER_REQUEST_TIMEOUT", "10"))
SCRAPER_SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".zip", ".docx")
SCRAPER_HEADERS = {
    "User-Agent": os.getenv("SCRAPER_USER_AGENT", DEFAULT_SCRAPER_USER_AGENT)
}

# ---------------------------------------------------------------------------
# Text chunking settings
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# ---------------------------------------------------------------------------
# Vector DB / embeddings settings
# ---------------------------------------------------------------------------
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "iit-pkd-index")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY must be set")

# How many chunks we pull from Pinecone BEFORE removing junk (menu) chunks.
RETRIEVER_FETCH_K = int(os.getenv("RETRIEVER_FETCH_K", "250"))
# How many CLEAN chunks we finally give to the LLM.
RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "7"))

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "models/gemini-embedding-2")

# Upload this many chunks at a time, then wait this many seconds
# (Gemini free tier allows about 100 requests per minute).
INGESTION_BATCH_SIZE = int(os.getenv("INGESTION_BATCH_SIZE", "50"))
INGESTION_BATCH_PAUSE = int(os.getenv("INGESTION_BATCH_PAUSE", "65"))

# ---------------------------------------------------------------------------
# LLM settings (Gemini)
# ---------------------------------------------------------------------------
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gemini-3.1-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# Max tokens per answer (thinking + real answer together). If you see the
# "response was cut off" message, raise this number.
LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "2048"))

# ---------------------------------------------------------------------------
# Time settings
# ---------------------------------------------------------------------------
# Minutes ahead of UTC for the institute's clock. India = 5h30m = 330.
TIMEZONE_OFFSET_MINUTES = int(os.getenv("TIMEZONE_OFFSET_MINUTES", "330"))

# ---------------------------------------------------------------------------
# WhatsApp settings
# ---------------------------------------------------------------------------
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN")
WHATSAPP_GRAPH_API_VERSION = os.getenv("WHATSAPP_GRAPH_API_VERSION", "v18.0")
WHATSAPP_GRAPH_BASE_URL = os.getenv(
    "WHATSAPP_GRAPH_BASE_URL", "https://graph.facebook.com"
)
WHATSAPP_MESSAGE_TYPE = os.getenv("WHATSAPP_MESSAGE_TYPE", "text")

# ---------------------------------------------------------------------------
# Chat memory settings
# ---------------------------------------------------------------------------
# How many past messages we remember per conversation (4 = last 2 exchanges).
CHAT_HISTORY_MAX_MESSAGES = int(os.getenv("CHAT_HISTORY_MAX_MESSAGES", "4"))
# A conversation is forgotten after this many seconds without a new message.
CHAT_HISTORY_TTL_SECONDS = int(os.getenv("CHAT_HISTORY_TTL_SECONDS", "1800"))
# At most this many conversations are kept at the same time.
CHAT_HISTORY_MAX_SESSIONS = int(os.getenv("CHAT_HISTORY_MAX_SESSIONS", "1000"))
# Long messages are cut to this many characters before being remembered
# (keeps the prompt small and the LLM cost low).
CHAT_HISTORY_MESSAGE_MAX_CHARS = int(os.getenv("CHAT_HISTORY_MESSAGE_MAX_CHARS", "500"))