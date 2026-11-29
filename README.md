# IIT Palakkad Helpbot 🎓

A chatbot that answers questions about IIT Palakkad. It reads the institute website (and some PDFs, like the bus timings), stores the text in a vector database, and uses an LLM to answer from that text.

This type of bot is called **RAG** (Retrieval-Augmented Generation): first it *finds* the right pieces of text, then the LLM *writes* the answer using only those pieces.

---

## 1. How it works

```
Website pages + PDFs
        │  (scrape, clean, split into chunks)
        ▼
 Gemini embeddings ──► Pinecone (vector database)
                              ▲
 Question ──► QueryService ───┘  finds the best chunks
                 │
                 ├─ 1. Escalation check  (fees, hostel, ragging... → office contacts, no LLM)
                 ├─ 2. Cache check       (same first question asked before → saved answer)
                 ├─ 3. Gemini LLM        (answers using the chunks + chat history)
                 ├─ 4. Chat memory       (remembers the last few messages per conversation)
                 └─ 5. Analytics log     (SQLite file: analytics.db)
```

`QueryService` is the **only** place that does these steps. The API, the terminal chat, the Streamlit page and WhatsApp all call it.

---

## 2. Project layout

```
asgi.py                  FastAPI server: /chat, /webhook (WhatsApp), /analytics
app.py                   Streamlit chat page
main.py                  Terminal chat
config.py                ALL settings (reads .env). Only this file calls os.getenv()
update_database.py       Scrape the website and fill Pinecone
ingest_pdf.py            Add one PDF (e.g. bus timings) to Pinecone
reset_index.py           Delete everything in the Pinecone index (asks first)
debug_retrieval.py       Shows what is in Pinecone and what a search returns

backend/
  query_service.py       The one place that answers a question
  service_factory.py     Builds QueryService with the shared cache, logger, memory
  chain_builder.py       Prompt + retriever + LLM (the RAG chain)
  DatabaseBuilder/
    Webscraping/scraper.py   Finds pages and loads their text
    text_cleaning.py         Removes menus, duplicate lines, blank-line noise
    vector_store.py          Uploads chunks to Pinecone in batches
  utils/
    analytics.py         SQLite query log
    cache_utils.py       In-memory answer cache (24h)
    chunk_id_utils.py    Fixed chunk ids (so re-ingestion replaces, not duplicates)
    chunking_utils.py    Splits text into chunks, adds page title
    batching_utils.py    Splits a list into batches
    embeddings_utils.py  Gemini embeddings
    escalation.py        Rules for questions the bot should not answer
    link_discovery.py    Crawls internal links of the website
    memory_utils.py      Chat memory per conversation
    pinecone_index_utils.py  Finds or creates the Pinecone index
    response_utils.py    Cleans the LLM output
    time_utils.py        Institute time (IST) for "next bus" questions
interface/cli.py         Terminal chat loop
whatsapp/                WhatsApp sender and helpers
tests/                   Unit tests (pytest)
```

---

## 3. What you need

- Python 3.11 or newer (the tests run on 3.11, the Docker image uses 3.12)
- A **Pinecone** account and API key
- A **Google AI Studio** API key (Gemini is used for both embeddings and answers)
- Docker (only if you want to run it in a container)

---

## 4. Setup

```bash
# 1. Go to the project folder
cd IITPKD_Helpbot

# 2. Make and turn on a virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install the packages
pip install -r requirements.txt

# 4. Make your settings file
cp .env.example .env
```

Open `.env` and fill in at least:

```
PINECONE_API_KEY=your-pinecone-key
GOOGLE_API_KEY=your-google-key
```

> **Never commit `.env`.** It is already in `.gitignore` and `.dockerignore`.

---

## 5. Settings (`.env`)

Everything except the two keys above is optional. The defaults are:

| Setting | Default | What it does |
|---|---|---|
| `PINECONE_API_KEY` | **required** | Pinecone key. The app stops without it. |
| `GOOGLE_API_KEY` | **required** | Gemini key (embeddings + answers). |
| `PINECONE_INDEX_NAME` | `iit-pkd-index` | Base name. The real index is `<name>-<vector size>`, e.g. `iit-pkd-index-3072`. |
| `EMBEDDING_MODEL_NAME` | `models/gemini-embedding-2` | Changing it means you must re-ingest everything. |
| `LLM_MODEL_NAME` | `gemini-3.1-flash-lite` | The answering model. |
| `LLM_TEMPERATURE` | `0` | 0 = same answer every time. |
| `LLM_MAX_OUTPUT_TOKENS` | `2048` | Raise it if you see "response was cut off". |
| `RETRIEVER_FETCH_K` | `250` | Chunks pulled from Pinecone before removing menu junk. |
| `RETRIEVER_TOP_K` | `7` | Clean chunks given to the LLM. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunk settings used at ingestion. |
| `INGESTION_BATCH_SIZE` | `50` | Chunks uploaded at a time. |
| `INGESTION_BATCH_PAUSE` | `65` | Seconds to wait between batches (Gemini rate limit). |
| `INGESTION_SKIP_EXISTING` | `false` | `true` = skip chunks already in Pinecone (use to resume). |
| `SCRAPER_BASE_URL` | `https://iitpkd.ac.in/` | Where the crawl starts. |
| `SCRAPER_DISCOVERY_MAX_PAGES` | `25` | Max links the crawler collects while discovering. |
| `SCRAPER_TARGET_MAX_PAGES` | `100` | Max pages that are scraped. |
| `CHAT_HISTORY_MAX_MESSAGES` | `4` | Messages remembered per conversation. |
| `CHAT_HISTORY_TTL_SECONDS` | `1800` | A conversation is forgotten after this idle time. |
| `TIMEZONE_OFFSET_MINUTES` | `330` | IST = UTC + 5:30. |
| `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN` | empty | Only needed for WhatsApp. |

---

## 6. Fill the database (do this before asking questions)

The bot knows nothing until Pinecone has data.

```bash
# The website
python update_database.py

# The bus timings (use the CURRENT PDF link from the institute website)
python ingest_pdf.py "https://iitpkd.ac.in/sites/default/files/.../bus.pdf"
```

Good to know:

- `update_database.py` is slow on purpose: it uploads 50 chunks, then waits 65 seconds, and repeats.
- Running it again is safe. Every chunk has a fixed id, so Pinecone **replaces** old chunks instead of adding copies.
- **Gemini free tier allows about 1000 embedding requests per day.** If you hit the limit, the script stops with a clear message. Set `INGESTION_SKIP_EXISTING=true` in `.env` and run it again after the quota resets. Set it back to `false` once the first full load is done, otherwise changed pages will not update.
- Only ingest the PDFs that are valid *today*. Old and new bus schedules in the same index will confuse the answers.
- To wipe the index and start fresh: `python reset_index.py` (it asks you to type `yes`).
- To see what is in Pinecone and what a search returns: `python debug_retrieval.py`.

---

## 7. Run the bot

**Terminal chat**

```bash
python main.py
```

**API server (FastAPI)**

```bash
uvicorn asgi:app --reload
```

It runs at http://localhost:8000. Try it:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Who is the director?", "session_id": "test-1"}'
```

- `session_id` is any text you choose. Use the same one for every message of one conversation, so the bot remembers it. Leave it out for no memory.

| Route | What it does |
|---|---|
| `POST /chat` | Ask a question. Returns `answer` and `cached`. |
| `GET /analytics` | Usage stats and the 10 most recent questions. |
| `GET /webhook`, `POST /webhook` | WhatsApp (Meta) webhook. |

**Streamlit page**

```bash
streamlit run app.py
```

Each browser tab is one conversation. Refreshing the page starts a new one.

---

## 8. Run the tests

```bash
pytest              # all tests
pytest -v           # show every test name
pytest tests/test_text_cleaning.py   # one file
```

The tests use fake data. They need no internet, no API keys and no Pinecone. (`tests/conftest.py` sets a fake Pinecone key.)

The same tests run on GitHub for every push and pull request to `main` (`.github/workflows/workflow.yml`).

---

## 9. Docker

The `.dockerignore` file keeps `.env` **out** of the image, so your keys are never baked in. You pass them when the container starts.

**Build**

```bash
docker build -t iitpkd-helpbot .
```

**Run**

```bash
docker run --env-file .env -p 8000:8000 iitpkd-helpbot
```

Open http://localhost:8000/analytics to check that it is alive.

**With Docker Compose**

`compose.yaml` needs one extra line so it can read your `.env`:

```yaml
services:
  server:
    build:
      context: .
    ports:
      - 8000:8000
    env_file:
      - .env
```

Then:

```bash
docker compose up --build      # build and start
docker compose down            # stop
```

Good to know:

- The container runs `uvicorn asgi:app` (the API). It does not run Streamlit or the terminal chat.
- The container runs as a normal user (`appuser`), not as root.
- `analytics.db` and the chat memory live inside the container. They are **lost when the container is removed**.
- On Apple Silicon (M1/M2) building for a normal cloud server, use: `docker build --platform=linux/amd64 -t iitpkd-helpbot .`

---

## 10. Weekly update (GitHub Actions)

`.github/workflows/cron_ingest.yml` runs `update_database.py` every Sunday at 00:00 UTC. You can also start it by hand from the "Actions" tab.

In the repository settings, add these **secrets**: `PINECONE_API_KEY` and `GOOGLE_API_KEY`.

---

## 11. Add or change an escalation rule

Open `backend/utils/escalation.py`. Each rule is a pattern and the message to send. If a question matches, the bot answers with the message and does **not** call the LLM. Add a test for the new rule in `tests/test_escalation.py`.

---

## 12. If something goes wrong

| What you see | Why | What to do |
|---|---|---|
| `429 RESOURCE_EXHAUSTED` (embedding) | Gemini daily free quota used up | Wait for the reset (about a day) or turn on billing. Resume with `INGESTION_SKIP_EXISTING=true`. |
| "I don't have verified information about that..." for everything | The Pinecone index is empty or has no matching pages | Run `python debug_retrieval.py`, then `update_database.py`. |
| `No module named 'backend.something'` | The file is missing, in the wrong folder, or its name has a typo | Check with `ls backend/`. Restart the app after adding a file. |
| `PINECONE_API_KEY must be set` | `.env` is missing or you are in the wrong folder | Run from the project folder and check `.env`. |
| A second, empty index appears in Pinecone | The embedding model changed (different vector size) | Put the old model name back, or re-ingest everything. |
| Old answers after fixing the data | Answers are cached for 24 hours | Restart the server. |
| "Response was cut off" | The answer was longer than `LLM_MAX_OUTPUT_TOKENS` | Raise that setting. |
| `load_dotenv` problems / missing keys | `config.py` reads the environment when it is imported | Call `load_dotenv()` *before* `import config`. |

---

## 13. Rules of this codebase

- One job per file. Shared state goes in a class.
- All settings live in `config.py`. No magic numbers elsewhere.
- Names: `ALL_CAPS` for constants, `PascalCase` for classes, `_leading_underscore` for private functions.
- Every function and class has a short description: what it does, inputs, outputs, dependencies, and who calls it.
- Small helper functions, so each one is easy to test.
- Every new feature gets a test in `tests/`.