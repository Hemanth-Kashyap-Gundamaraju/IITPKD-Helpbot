"""
Description: Central settings file for the whole project. Every value here
    comes from an environment variable (set in .env locally, or in deployment),
    with a sensible default for local development.
Inputs: none (runs once on import).
Outputs: none.
Dependencies: python-dotenv (to load the .env file).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# User agents (used for HTTP clients and scraping)
# ---------------------------------------------------------------------------
DEFAULT_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chatbot/1.0"
USER_AGENT = os.getenv("USER_AGENT", DEFAULT_USER_AGENT)
os.environ.setdefault("USER_AGENT", USER_AGENT)
APP_ENV = os.getenv("APP_ENV", "local").strip().lower()

DEFAULT_SCRAPER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
)

# ---------------------------------------------------------------------------
# Scraper settings
# ---------------------------------------------------------------------------
TARGET_URLS = [
    "https://iitpkd.ac.in/",
    "https://iitpkd.ac.in/academics",
    "https://iitpkd.ac.in/programs",
    "https://iitpkd.ac.in/btech-admissions-2026-27",
    "https://iitpkd.ac.in/faqs-btechfreshers",
    "https://iitpkd.ac.in/history",
    "https://iitpkd.ac.in/news/reins-iit-palakkad-change-hands",
    "https://mme.iitpkd.ac.in/",
    "https://cse.iitpkd.ac.in/faculty/",
    "https://ee.iitpkd.ac.in/faculty",
    "https://ce.iitpkd.ac.in/faculty",
    "https://iitpkd.ac.in/ds",
    "https://iitpkd.ac.in/hss",
    "https://mfsdsai.iitpkd.ac.in/",
    "https://mfsdsai.iitpkd.ac.in/administration.php",
    "https://mfsdsai.iitpkd.ac.in/faculty.php",
    "https://mfsdsai.iitpkd.ac.in/about.php",
    "https://mfsdsai.iitpkd.ac.in/btechdse.php",
    "https://mfsdsai.iitpkd.ac.in/dualdegree.php",
    "https://iitpkd.ac.in/tenders",
    "https://iitpkd.ac.in/hostels",
    "https://iitpkd.ac.in/scholarships-and-financial-assistance",
    "https://cdc.iitpkd.ac.in/",
    "https://cdc.iitpkd.ac.in/page/ug-department-wise-placement-statistics",
    "https://cdc.iitpkd.ac.in/page/placement-report-2023",
]

ECOSYSTEM_SITE_ROOTS = [
    "https://iitpkd.ac.in/",
    "https://cse.iitpkd.ac.in/",
    "https://ee.iitpkd.ac.in/",
    "https://ce.iitpkd.ac.in/",
    "https://me.iitpkd.ac.in/",
    "https://mme.iitpkd.ac.in/",
    "https://mfsdsai.iitpkd.ac.in/",
    "https://math.iitpkd.ac.in/",
    "https://essence.iitpkd.ac.in/",
    "https://cdc.iitpkd.ac.in/",
    "https://cif.iitpkd.ac.in/",
    "https://icsr.iitpkd.ac.in/",
    "https://pgadmit.iitpkd.ac.in/",
    "https://resap.iitpkd.ac.in/",
    "https://facap.iitpkd.ac.in/",
    "https://ir.iitpkd.ac.in/",
    "https://lib.iitpkd.ac.in/",
    "https://core.iitpkd.ac.in/",
    "https://gscoe.iitpkd.ac.in/",
    "https://cet.iitpkd.ac.in/",
    "https://joinus.iitpkd.ac.in/",
    "https://techin-iitpkd.org/",
    "https://iptif.tech/",
    "https://cci-iitpkd.github.io/",
    "https://mathcircle.iitpkd.ac.in/",
]

DEFAULT_SCRAPER_BASE_URL = TARGET_URLS[0]
SCRAPER_BASE_URL = os.getenv("SCRAPER_BASE_URL", DEFAULT_SCRAPER_BASE_URL)
SCRAPER_DISCOVERY_MAX_PAGES = int(os.getenv("SCRAPER_DISCOVERY_MAX_PAGES", "25"))
SCRAPER_TARGET_MAX_PAGES = int(os.getenv("SCRAPER_TARGET_MAX_PAGES", "100"))
SCRAPER_SITE_MAX_PAGES = int(os.getenv("SCRAPER_SITE_MAX_PAGES", "25"))
SCRAPER_REQUEST_TIMEOUT = int(os.getenv("SCRAPER_REQUEST_TIMEOUT", "10"))
SCRAPER_SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".zip", ".docx", ".xlsx", ".pptx", ".csv", ".doc", ".xml")
SCRAPER_HEADERS = {
    "User-Agent": os.getenv("SCRAPER_USER_AGENT", DEFAULT_SCRAPER_USER_AGENT)
}

# ---------------------------------------------------------------------------
# Text chunking settings
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# ---------------------------------------------------------------------------
# Vector DB, Embeddings & Cache settings
# ---------------------------------------------------------------------------
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "iit-pkd-index")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY must be set in environment")

RETRIEVER_FETCH_K = int(os.getenv("RETRIEVER_FETCH_K", "60"))
RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "10"))

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "models/gemini-embedding-2")
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.98"))

VECTOR_DB_RETRY_ATTEMPTS = int(os.getenv("VECTOR_DB_RETRY_ATTEMPTS", "4"))
VECTOR_DB_RETRY_SLEEP_BASE = float(os.getenv("VECTOR_DB_RETRY_SLEEP_BASE", "4"))
VECTOR_DB_RETRY_SLEEP_JITTER_MIN = float(os.getenv("VECTOR_DB_RETRY_SLEEP_JITTER_MIN", "1"))
VECTOR_DB_RETRY_SLEEP_JITTER_MAX = float(os.getenv("VECTOR_DB_RETRY_SLEEP_JITTER_MAX", "3"))

# Upload in batches to stay within Gemini embedding free-tier quotas (~100 RPM)
INGESTION_BATCH_SIZE = int(os.getenv("INGESTION_BATCH_SIZE", "90"))
INGESTION_RATE_LIMIT_COOLDOWN = int(os.getenv("INGESTION_RATE_LIMIT_COOLDOWN", "65"))
INGESTION_BATCH_PAUSE = int(os.getenv("INGESTION_BATCH_PAUSE", "62"))
INGESTION_SKIP_EXISTING = os.getenv("INGESTION_SKIP_EXISTING", "false").strip().lower() == "true"

# ---------------------------------------------------------------------------
# LLM settings (Groq 120B default + Gemini Flash Lite fallback)
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
LLM_FALLBACK_MODEL_NAME = os.getenv("LLM_FALLBACK_MODEL_NAME", "gemini-3.5-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4000"))

# ---------------------------------------------------------------------------
# Time settings
# ---------------------------------------------------------------------------
# Minutes ahead of UTC for the institute's clock. India = 5h30m = 330.
TIMEZONE_OFFSET_MINUTES = int(os.getenv("TIMEZONE_OFFSET_MINUTES", "330"))

# ---------------------------------------------------------------------------
# Rate limiting & Chat memory settings
# ---------------------------------------------------------------------------
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "150"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "3600"))

CHAT_HISTORY_MAX_MESSAGES = int(os.getenv("CHAT_HISTORY_MAX_MESSAGES", "6"))
CHAT_HISTORY_TTL_SECONDS = int(os.getenv("CHAT_HISTORY_TTL_SECONDS", "1800"))
CHAT_HISTORY_MAX_SESSIONS = int(os.getenv("CHAT_HISTORY_MAX_SESSIONS", "1000"))
CHAT_HISTORY_MESSAGE_MAX_CHARS = int(os.getenv("CHAT_HISTORY_MESSAGE_MAX_CHARS", "1500"))
# ---------------------------------------------------------------------------
# Login settings
# ---------------------------------------------------------------------------
# Comma-separated email domains allowed to log in. Add "iitpkd.ac.in" later if staff should log in too.
AUTH_ALLOWED_EMAIL_DOMAINS = tuple(
    domain.strip().lower()
    for domain in os.getenv("AUTH_ALLOWED_EMAIL_DOMAINS", "smail.iitpkd.ac.in").split(",")
    if domain.strip()
)
# True = Google must also say the account belongs to that domain (the "hd" claim).
AUTH_REQUIRE_HOSTED_DOMAIN = os.getenv("AUTH_REQUIRE_HOSTED_DOMAIN", "true").strip().lower() == "true"
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
AUTH_COOKIE_NAME = os.getenv("AUTH_COOKIE_NAME", "iitpkd_login")
AUTH_TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", str(7 * 24 * 3600)))
# Keep false on localhost. Set to true when the site runs on https.
AUTH_COOKIE_SECURE = os.getenv("AUTH_COOKIE_SECURE", "false").strip().lower() == "true"
AUTH_DB_PATH = os.getenv("AUTH_DB_PATH", str(PROJECT_ROOT / "data" / "users.db"))

# ---------------------------------------------------------------------------
# WhatsApp Meta API settings
# ---------------------------------------------------------------------------
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN")
WHATSAPP_APP_SECRET = os.getenv("WHATSAPP_APP_SECRET", "")
WHATSAPP_GRAPH_API_VERSION = os.getenv("WHATSAPP_GRAPH_API_VERSION", "v18.0")
WHATSAPP_GRAPH_BASE_URL = os.getenv("WHATSAPP_GRAPH_BASE_URL", "https://graph.facebook.com")
WHATSAPP_MESSAGE_TYPE = os.getenv("WHATSAPP_MESSAGE_TYPE", "text")
