from langchain_pinecone import PineconeVectorStore
import config
import time
from backend.utils.embeddings_utils import get_embeddings
from backend.utils.chunking_utils import chunk_documents
from backend.utils.batching_utils import split_into_batches
from backend.utils.chunk_id_utils import (
    build_chunk_ids,
    attach_content_hashes,
    CONTENT_HASH_KEY,
)
from backend.utils.pinecone_index_utils import get_or_create_index, fetch_stored_hashes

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
    """
    Description: Raised when the embedding API says the daily quota is used up.
    Utilities: raised by _upload_batch_or_stop(), caught by update_database.py.
    """


def _is_quota_error(error):
    """
    Description: Checks if an error means "the API quota is used up".
    Inputs: error (an exception). Reads global QUOTA_ERROR_MARKER.
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by _upload_batch_or_stop().
    """
    return QUOTA_ERROR_MARKER in str(error)


def _is_unchanged(chunk, chunk_id, stored_hashes):
    """
    Description: Checks if this exact chunk text is already in Pinecone.
        A chunk that is missing, or stored without a content code, counts
        as changed (so it gets uploaded).
    Inputs: chunk (Document), chunk_id (string), stored_hashes (dict from
        fetch_stored_hashes()). Reads global CONTENT_HASH_KEY.
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by _keep_changed().
    """
    return stored_hashes.get(chunk_id) == chunk.metadata[CONTENT_HASH_KEY]


def _keep_changed(index_name, batch, batch_ids):
    """
    Description: Removes the chunks that are already in Pinecone with the
        same text, so we do not pay for their embeddings again.
    Inputs: index_name (string), batch (list of chunks), batch_ids (list of
        ids, same length).
    Outputs: returns (chunks, ids) - two lists of the same length.
    Dependencies: calls fetch_stored_hashes(), _is_unchanged().
    Utilities: called by _upload_one_batch().
    """
    stored_hashes = fetch_stored_hashes(index_name, batch_ids)
    kept = [
        (chunk, chunk_id)
        for chunk, chunk_id in zip(batch, batch_ids)
        if not _is_unchanged(chunk, chunk_id, stored_hashes)
    ]
    return [chunk for chunk, _ in kept], [chunk_id for _, chunk_id in kept]


def _is_last_batch(batch_number, total_batches):
    """
    Description: Checks if we are on the final batch (no pause needed after it).
    Inputs: batch_number (int, starts at 1), total_batches (int).
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by _build_vector_db().
    """
    return batch_number == total_batches


def _pause_between_batches():
    """
    Description: Waits so we do not hit the embedding API rate limit.
    Inputs: none. Reads globals config.INGESTION_BATCH_PAUSE,
        BATCH_PAUSE_MESSAGE.
    Outputs: no return value.
    Dependencies: none.
    Utilities: called by _build_vector_db().
    """
    print(BATCH_PAUSE_MESSAGE.format(seconds=config.INGESTION_BATCH_PAUSE))
    time.sleep(config.INGESTION_BATCH_PAUSE)


def _upload_one_batch(vector_store, index_name, batch, batch_ids, batch_number, total_batches):
    """
    Description: Uploads one batch with its fixed ids, after removing the
        chunks that did not change. Prints progress. Same id = the old
        chunk is replaced, not copied.
    Inputs: vector_store, index_name (string), batch (list of chunks),
        batch_ids (list of ids, same length), batch_number (int),
        total_batches (int). Reads globals BATCH_PROGRESS_MESSAGE,
        SKIP_BATCH_MESSAGE.
    Outputs: returns how many chunks were really uploaded (0 = the whole
        batch was skipped, so no rate-limit pause is needed).
    Dependencies: calls _keep_changed().
    Utilities: called by _upload_batch_or_stop().
    """
    batch, batch_ids = _keep_changed(index_name, batch, batch_ids)
    if not batch:
        print(SKIP_BATCH_MESSAGE.format(number=batch_number, total=total_batches))
        return 0

    print(BATCH_PROGRESS_MESSAGE.format(number=batch_number, total=total_batches, count=len(batch)))
    vector_store.add_documents(batch, ids=batch_ids)
    return len(batch)


def _upload_batch_or_stop(vector_store, index_name, batch, batch_ids, batch_number, total_batches):
    """
    Description: Runs _upload_one_batch() and turns a "quota used up"
        error into a clear QuotaExhaustedError. Any other error is passed on
        unchanged.
    Inputs: same as _upload_one_batch(). Reads global QUOTA_STOP_MESSAGE.
    Outputs: returns how many chunks were uploaded. Raises QuotaExhaustedError
        when the embedding quota is used up.
    Dependencies: calls _upload_one_batch(), _is_quota_error().
    Utilities: called by _build_vector_db().
    """
    try:
        return _upload_one_batch(
            vector_store, index_name, batch, batch_ids, batch_number, total_batches
        )
    except Exception as error:
        if _is_quota_error(error):
            raise QuotaExhaustedError(QUOTA_STOP_MESSAGE) from error
        raise


def _print_summary(chunks, uploaded_count):
    """
    Description: Prints how many chunks were uploaded and how many were
        skipped, so you can see how much embedding quota the run used.
    Inputs: chunks (full list), uploaded_count (int). Reads global SUMMARY_MESSAGE.
    Outputs: no return value. Prints to the terminal.
    Dependencies: none.
    Utilities: called by _build_vector_db().
    """
    skipped_count = len(chunks) - uploaded_count
    print(SUMMARY_MESSAGE.format(uploaded=uploaded_count, skipped=skipped_count))


def _build_vector_db(chunks, embeddings):
    """
    Description: Connects to the Pinecone index and uploads the chunks in
        small batches (with fixed ids and content codes). Chunks that did
        not change are skipped, and the pause only happens after a batch
        that really uploaded something.
    Inputs: chunks (list), embeddings (embeddings model). Reads global
        config.INGESTION_BATCH_SIZE.
    Outputs: returns the PineconeVectorStore object. Raises
        QuotaExhaustedError if the embedding quota runs out.
    Dependencies: calls get_or_create_index(), attach_content_hashes(),
        build_chunk_ids(), split_into_batches(), _upload_batch_or_stop(),
        _is_last_batch(), _pause_between_batches(), _print_summary().
    Utilities: called by initialize_vector_db().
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
    return vector_store


def initialize_vector_db(documents):
    """
    Description: Chunks scraped text documents and uploads them to the
        Pinecone vector database.
    Inputs: documents (list of raw Document objects). Reads global
        config.RETRIEVER_TOP_K. Reads globals NO_DOCUMENTS_MESSAGE,
        NO_CHUNKS_MESSAGE, CHUNK_COUNT_MESSAGE.
    Outputs: returns a retriever object, or None if ingestion was skipped.
    Dependencies: calls backend.utils.chunking_utils.chunk_documents(),
        get_embeddings(), _build_vector_db().
    Utilities: called by update_database.py.
    """
    if not documents:
        print(NO_DOCUMENTS_MESSAGE)
        return None

    chunks = chunk_documents(documents)
    print(CHUNK_COUNT_MESSAGE.format(count=len(chunks)))

    if not chunks:
        print(NO_CHUNKS_MESSAGE)
        return None

    embeddings = get_embeddings()
    vector_db = _build_vector_db(chunks, embeddings)

    return vector_db.as_retriever(search_kwargs={"k": config.RETRIEVER_TOP_K})