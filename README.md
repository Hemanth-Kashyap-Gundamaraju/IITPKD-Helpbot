# IITPKD Helpbot 🎓

AI assistant for IIT Palakkad (`iitpkd.ac.in`), combining **Hybrid Retrieval-Augmented Generation** (Sparse `BM25Okapi` + Dense Pinecone + Reciprocal Rank Fusion + MMR Reranking), deterministic campus bus resolution, a persistent two-tier Semantic Vector Cache, rolling conversational memory, CRAG web fallback, WhatsApp Cloud API integration, Streamlit UI, and a Web Chat SPA.

---

## 1. Architecture

1. **Fast-Paths & Pre-processing (`backend/pipeline.py`, `backend/utils/escalation.py`, `backend/utils/bus_schedule.py`, `backend/utils/query_utils.py`)**
   - **Greeting / Thanks Fast-Path:** Handles casual greetings/acknowledgments without consuming LLM quota.
   - **Escalation Interceptor:** Regex rules route urgent administrative/personal issues (fees, hostel room allotment, CITF/smail login, medical emergencies, anti-ragging) directly to office contacts.
   - **IST-Aware Bus Schedule Resolver:** Deterministically answers Sahyadri <-> Nila, Palakkad Town, and Wise Park queries using institute time (`backend/utils/time_utils.py`, UTC+05:30).
   - **Contextualization & Expansion:** Rewrites follow-up queries using per-session memory (`backend/utils/memory.py`) and expands campus acronyms (`cse`, `dse`, `mme`, `cdc`, `nila`, `sahyadri`, `josaa`).

2. **Two-Tier Persistent Semantic Cache (`backend/utils/cache_utils.py`)**
   - **Tier 1 (Exact Match):** SHA-256 lookup on normalized standalone queries.
   - **Tier 2 (Semantic Match):** NumPy cosine similarity against cached embeddings (`>= 0.94`), persisted in `data/response_cache.db`, guarded by `has_conflicting_qualifiers()` and clock-sensitive bypass (`_is_time_sensitive`), never caching truncated cutoff fallbacks.

3. **Dual-Path Hybrid Retrieval (`backend/chain_builder.py`, `backend/utils/bm25.py`, `backend/utils/reranker.py`)**
   - **Dense Path:** Pinecone similarity search (`models/gemini-embedding-2`).
   - **Sparse Path:** Full-corpus `BM25Okapi` over `data/chunks_corpus.json` (hydrated by ingestion or `sync_corpus_from_pinecone()`).
   - **Fusion & Reranking:** Reciprocal Rank Fusion (`k=60`), boilerplate menu filtering, URL/title matching bonus, and MMR diversity selection.

4. **LLM Generation & CRAG Fallback (`backend/pipeline.py`, `backend/utils/web_search.py`)**
   - Supports **both Groq** (`openai/gpt-oss-120b` + `openai/gpt-oss-20b` fallback) **and Google Gemini** (`gemini-*`) via `build_llm()`.
   - Strips `<think>...</think>` blocks cleanly (`backend/utils/response_utils.py`).
   - Automatically falls back to live DuckDuckGo + Wikipedia search (CRAG) when internal RAG context lacks the answer.

5. **Interfaces (`asgi.py`, `app.py`, `interface/cli.py`, `whatsapp/`)**
   - **FastAPI + Web SPA (`asgi.py`, `frontend/index.html`):** Serves Web UI at `/`, `/health`, `POST /chat`, `POST /feedback`, `POST /session/clear`, `POST /cache/clear`, `GET /analytics`.
   - **WhatsApp Cloud API (`asgi.py`, `whatsapp/`):** Meta webhook verification (`GET /webhook`), optional `X-Hub-Signature-256` verification, sliding-window rate limiting (`backend/utils/rate_limiter.py`), WhatsApp Markdown formatting, and 3800-char chunked replies (`POST /webhook`).
   - **Streamlit UI (`app.py`) & Terminal CLI (`main.py`):** Live telemetry sidebar in Streamlit; ticking `LoadingIndicator` + `'clear'` memory reset in CLI.

6. **Optional Moodle Course Materials (`backend/utils/moodle.py`, `asgi.py`)**
   - Students can connect their own read-only Moodle Web Services token and choose when a question uses their enrolled-course materials.
   - Moodle tokens are encrypted in the user database with `MOODLE_TOKEN_ENCRYPTION_KEY`; keep that key stable and private. Use HTTPS in deployment.
   - Moodle administrators must enable a read-only service for `core_webservice_get_site_info`, `core_enrol_get_users_courses`, and `core_course_get_contents`, and issue a token for each student. Configure `MOODLE_BASE_URL` and generate the encryption key with:
     ```bash
     python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
     ```
   - Graded Moodle assignments, quizzes, and workshops are excluded from retrieval. The assistant is instructed to explain concepts and guide reasoning rather than provide submission-ready answers, whether or not Moodle is selected. This is a model-level policy, not a replacement for institutional academic-integrity controls.
   - Disconnecting removes the locally stored token from this app; it does not revoke the token in Moodle. Revoke a token from Moodle if it may have been exposed.

---

## 2. Quick Start

```bash
cp .env.example .env
# Fill PINECONE_API_KEY, GOOGLE_API_KEY, and GROQ_API_KEY (unless using a gemini-* model)
# Optional Moodle setup: see section 1 above; never commit the Moodle encryption key.

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Data Ingestion & Maintenance

```bash
# Scrape website + TARGET_URLS, clean text, deduplicate via content hashes, upload to Pinecone & sync data/chunks_corpus.json
python update_database.py

# Ingest PDF (e.g. bus timings) with deterministic chunk IDs + local corpus sync
python ingest_pdf.py "https://iitpkd.ac.in/sites/default/files/2026-08/1591d7d7-ad08-41d7-88ca-25658c145acc.pdf"

# Inspect live Pinecone index stats and retrieval filtering
python debug_retrieval.py

# Wipe Pinecone index (asks for confirmation)
python reset_index.py
```

Ingestion assigns deterministic chunk IDs (`backend/utils/chunk_id_utils.py`) and content hashes so re-runs skip unchanged chunks to preserve Gemini embedding quota and stop cleanly on `QuotaExhaustedError`.

---

## 4. Running the Bot

```bash
# FastAPI Web UI + API + WhatsApp webhook (http://localhost:8000)
uvicorn asgi:app --host 0.0.0.0 --port 8000

# Streamlit UI
streamlit run app.py

# Terminal CLI
python main.py
```

### Docker
```bash
docker compose up --build                 # FastAPI Web UI + API on :8000
docker compose --profile streamlit up     # Also start Streamlit on :8501
```

---

## 5. Tests & Evaluation

```bash
pytest -v                       # Full offline unit & FastAPI integration suite
python evaluate_rag.py          # Offline BM25 vs Expansion + MMR benchmark
python evaluate_rag.py --live   # Live Pinecone + Hybrid RAG benchmark
```

---

## 6. Codebase Conventions

- Centralize all environment-driven settings in `config.py`.
- Keep modules focused on a single responsibility with concise docstrings.
- Protect all new features and fixes with offline unit tests in `tests/`.
