from langchain_pinecone import PineconeVectorStore
import config
import time
from backend.utils.embeddings_utils import get_embeddings
from backend.utils.chunking_utils import chunk_documents
from backend.utils.pinecone_index_utils import get_or_create_index
from backend.utils.batching_utils import split_into_batches

BATCH_PROGRESS_MESSAGE = "Uploading batch {number}/{total}..."
BATCH_PAUSE_MESSAGE = "Pausing for {seconds}s to respect Google GenAI rate limits..."


def _is_last_batch(batch_number, total_batches):
    """
    Description: Checks if we are on the final batch (no pause needed after it).
    Inputs: batch_number (int, starts at 1), total_batches (int).
    Outputs: returns True/False.
    Utilities: called by _build_vector_db().
    """
    return batch_number == total_batches


def _pause_between_batches():
    """
    Description: Waits so we do not hit the embedding API rate limit.
    Inputs: none. Reads globals config.INGESTION_BATCH_PAUSE,
        BATCH_PAUSE_MESSAGE.
    Outputs: no return value.
    Utilities: called by _build_vector_db().
    """
    print(BATCH_PAUSE_MESSAGE.format(seconds=config.INGESTION_BATCH_PAUSE))
    time.sleep(config.INGESTION_BATCH_PAUSE)


def _upload_one_batch(vector_store, batch, batch_number, total_batches):
    """
    Description: Uploads one batch of chunks and prints progress.
    Inputs: vector_store, batch (list of chunks), batch_number (int),
        total_batches (int). Reads global BATCH_PROGRESS_MESSAGE.
    Outputs: no return value.
    Utilities: called by _build_vector_db().
    """
    print(BATCH_PROGRESS_MESSAGE.format(number=batch_number, total=total_batches))
    vector_store.add_documents(batch)


def _build_vector_db(chunks, embeddings):
    """
    Description: Connects to the Pinecone index and uploads the chunks in
        small batches, pausing between batches for the rate limit.
    Inputs: chunks (list), embeddings (embeddings model). Reads global
        config.INGESTION_BATCH_SIZE.
    Outputs: returns the PineconeVectorStore object.
    Dependencies: calls get_or_create_index(), split_into_batches(),
        _upload_one_batch(), _is_last_batch(), _pause_between_batches().
    Utilities: called by initialize_vector_db().
    """
    index_name = get_or_create_index(embeddings)
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    batches = split_into_batches(chunks, config.INGESTION_BATCH_SIZE)
    total_batches = len(batches)
    for batch_number, batch in enumerate(batches, start=1):
        _upload_one_batch(vector_store, batch, batch_number, total_batches)
        if not _is_last_batch(batch_number, total_batches):
            _pause_between_batches()

    return vector_store

def initialize_vector_db(documents):
    """
    Description: Chunks scraped text documents and uploads them to the
        Pinecone vector database.
    Inputs: documents (list of raw Document objects). Reads global
        config.RETRIEVER_TOP_K.
    Outputs: returns a retriever object, or None if ingestion was skipped.
    Dependencies: calls backend.utils.chunking_utils.chunk_documents(),
        get_embeddings(), _build_vector_db().
    Utilities: called by main.py (via backend.vector_store.initialize_vector_db).
    """
    if not documents:
        print(
            "Error: No scraped documents were returned, so vector ingestion was skipped."
        )
        return None

    chunks = chunk_documents(documents)
    print(f"Generated {len(chunks)} text chunks. Mapping vectors via Google API...")

    if not chunks:
        print(
            "Error: Generated 0 text chunks. Ingestion halted to prevent database wipe."
        )
        return None

    embeddings = get_embeddings()
    vector_db = _build_vector_db(chunks, embeddings)

    return vector_db.as_retriever(search_kwargs={"k": config.RETRIEVER_TOP_K})
