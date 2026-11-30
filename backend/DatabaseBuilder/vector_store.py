import json
import time
from langchain_pinecone import PineconeVectorStore

import config
from backend.utils.batching_utils import split_into_batches
from backend.utils.chunk_id_utils import (
    CONTENT_HASH_KEY,
    attach_content_hashes,
    build_chunk_ids,
)
from backend.utils.chunking_utils import chunk_documents
from backend.utils.embeddings_utils import get_embeddings
from backend.utils.pinecone_index_utils import fetch_stored_hashes, get_or_create_index

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
BATCH_PROGRESS_MESSAGE = "Uploading batch {number}/{total} ({count} chunks)..."
BATCH_PAUSE_MESSAGE = "Pausing for {seconds}s to respect Google GenAI rate limits..."
SKIP_BATCH_MESSAGE = "Batch {number}/{total}: nothing changed, skipping."
SUMMARY_MESSAGE = "Done: {uploaded} chunks uploaded, {skipped} skipped (unchanged)."

NO_DOCUMENTS_MESSAGE = (
    "Error: No scraped documents were returned, so vector ingestion was skipped."
)
NO_CHUNKS_MESSAGE = (
    "Error: Generated 0 text chunks. Ingestion halted to prevent database wipe."
)
CHUNK_COUNT_MESSAGE = "Generated {count} text chunks. Mapping vectors via Google API..."

QUOTA_ERROR_MARKER = "RESOURCE_EXHAUSTED"
QUOTA_STOP_MESSAGE = (
    "Stopped: the embedding quota is used up. Wait for it to reset, then run "
    "update_database.py again. Chunks that are already uploaded are skipped "
    "automatically, so it continues where it stopped."
)


class QuotaExhaustedError(Exception):
    """Raised when the embedding API reports that the daily/minute quota is exhausted."""


def _is_quota_error(error) -> bool:
    """Checks if an exception represents an API quota exhaustion error."""
    return QUOTA_ERROR_MARKER in str(error)


def _is_unchanged(chunk, chunk_id, stored_hashes) -> bool:
    """Returns True when Pinecone already holds this chunk ID with an identical content hash."""
    return stored_hashes.get(chunk_id) == chunk.metadata[CONTENT_HASH_KEY]


def _keep_changed(index_name, batch, batch_ids):
    """Filters out chunks whose content hash in Pinecone matches the current text."""
    stored_hashes = fetch_stored_hashes(index_name, batch_ids)
    kept = [
        (chunk, chunk_id)
        for chunk, chunk_id in zip(batch, batch_ids)
        if not _is_unchanged(chunk, chunk_id, stored_hashes)
    ]
    return [chunk for chunk, _ in kept], [chunk_id for _, chunk_id in kept]


def _is_last_batch(batch_number, total_batches) -> bool:
    return batch_number == total_batches


def _pause_between_batches():
    print(BATCH_PAUSE_MESSAGE.format(seconds=config.INGESTION_BATCH_PAUSE))
    time.sleep(config.INGESTION_BATCH_PAUSE)


def _upload_one_batch(vector_store, index_name, batch, batch_ids, batch_number, total_batches):
    """Uploads changed chunks in one batch with deterministic IDs, skipping unchanged ones."""
    batch, batch_ids = _keep_changed(index_name, batch, batch_ids)
    if not batch:
        print(SKIP_BATCH_MESSAGE.format(number=batch_number, total=total_batches))
        return 0

    print(BATCH_PROGRESS_MESSAGE.format(number=batch_number, total=total_batches, count=len(batch)))
    vector_store.add_documents(batch, ids=batch_ids)
    return len(batch)


def _upload_batch_or_stop(vector_store, index_name, batch, batch_ids, batch_number, total_batches):
    """Wraps _upload_one_batch() and translates quota exhaustion into QuotaExhaustedError."""
    try:
        return _upload_one_batch(
            vector_store, index_name, batch, batch_ids, batch_number, total_batches
        )
    except Exception as error:
        if _is_quota_error(error):
            raise QuotaExhaustedError(QUOTA_STOP_MESSAGE) from error
        raise


def _print_summary(chunks, uploaded_count):
    skipped_count = len(chunks) - uploaded_count
    print(SUMMARY_MESSAGE.format(uploaded=uploaded_count, skipped=skipped_count))


def _persist_corpus_locally(chunks):
    """Saves text chunks and metadata locally to data/chunks_corpus.json for BM25 sparse search."""
    try:
        data_dir = config.PROJECT_ROOT / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        corpus_path = data_dir / "chunks_corpus.json"

        serializable = [
            {
                "page_content": c.page_content,
                "metadata": c.metadata,
            }
            for c in chunks
        ]

        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Persisted {len(serializable)} chunks to {corpus_path}")
    except Exception as e:
        print(f"[WARN] Could not persist corpus locally: {e}")


def _build_vector_db(chunks, embeddings):
    """
    Uploads chunks to Pinecone in rate-limited batches using deterministic IDs and
    content-hash deduplication, then persists the local BM25 corpus snapshot.
    """
    index_name = get_or_create_index(embeddings)
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    attach_content_hashes(chunks)
    chunk_ids = build_chunk_ids(chunks)
    chunk_batches = split_into_batches(chunks, config.INGESTION_BATCH_SIZE)
    id_batches = split_into_batches(chunk_ids, config.INGESTION_BATCH_SIZE)
    total_batches = len(chunk_batches)

    uploaded_count = 0
    for batch_number, (batch, batch_ids) in enumerate(zip(chunk_batches, id_batches), start=1):
        uploaded_in_batch = _upload_batch_or_stop(
            vector_store, index_name, batch, batch_ids, batch_number, total_batches
        )
        uploaded_count += uploaded_in_batch
        if uploaded_in_batch > 0 and not _is_last_batch(batch_number, total_batches):
            _pause_between_batches()

    _print_summary(chunks, uploaded_count)
    _persist_corpus_locally(chunks)
    return vector_store


def initialize_vector_db(documents):
    """Chunks scraped documents and syncs them to Pinecone + local BM25 corpus."""
    if not documents:
        print(NO_DOCUMENTS_MESSAGE)
        return None

    chunks = [
        c for c in chunk_documents(documents)
        if c.page_content and c.page_content.strip()
    ]
    print(CHUNK_COUNT_MESSAGE.format(count=len(chunks)))

    if not chunks:
        print(NO_CHUNKS_MESSAGE)
        return None

    embeddings = get_embeddings()
    vector_db = _build_vector_db(chunks, embeddings)

    return vector_db.as_retriever(search_kwargs={"k": config.RETRIEVER_TOP_K})
