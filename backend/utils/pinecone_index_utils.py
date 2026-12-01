import time
from pinecone import Pinecone, ServerlessSpec
from backend.utils.chunk_id_utils import CONTENT_HASH_KEY
import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
# How many times to check if a brand-new Pinecone index has finished
# spinning up, and how long to wait between checks.
INDEX_READY_CHECK_ATTEMPTS = 30
INDEX_READY_CHECK_SLEEP_SECONDS = 2


def _find_matching_index_name(client, embeddings):
    """
    Description: Works out which Pinecone index name matches the current
        embedding model's vector size (a Google embedding and a local
        HuggingFace embedding produce different-sized vectors, so they
        can't share an index). Split out from _get_or_create_index() so
        that function stays short and only handles the "create if
        missing" part.
    Inputs: client (Pinecone client), embeddings (embeddings model).
        Reads global config.PINECONE_INDEX_NAME.
    Outputs: returns (index_name or None, dimension). No globals changed.
    Dependencies: calls embeddings.embed_query().
    Utilities: called by _get_or_create_index().
    """
    target_name = config.PINECONE_INDEX_NAME
    existing_indexes = {item["name"] for item in client.list_indexes()}

    try:
        sample_vector = embeddings.embed_query("warmup")
        dimension = len(sample_vector)
    except Exception:
        # When embedding quota/API is temporarily exhausted at startup,
        # resolve the existing provisioned index instead of crashing server boot.
        prefixed = sorted(
            (name for name in existing_indexes if name.startswith(f"{target_name}-")),
            key=lambda n: int(n.rsplit("-", 1)[-1]) if n.rsplit("-", 1)[-1].isdigit() else 0,
            reverse=True,
        )
        fallback_name = prefixed[0] if prefixed else (target_name if target_name in existing_indexes else None)
        if fallback_name:
            index_info = client.describe_index(fallback_name)
            return fallback_name, index_info.get("dimension")
        raise

    preferred_name = f"{target_name}-{dimension}"

    if preferred_name in existing_indexes:
        index_info = client.describe_index(preferred_name)
        if index_info.get("dimension") == dimension:
            return preferred_name, dimension

    if target_name in existing_indexes:
        index_info = client.describe_index(target_name)
        if index_info.get("dimension") == dimension:
            return target_name, dimension

    return None, dimension


def _wait_until_index_ready(client, index_name):
    """
    Description: Polls Pinecone until a freshly created index reports
        itself as "Ready", so we don't try to write to it too early.
    Inputs: client (Pinecone client), index_name (string). Reads globals
        INDEX_READY_CHECK_ATTEMPTS, INDEX_READY_CHECK_SLEEP_SECONDS.
    Outputs: no return value.
    Dependencies: none.
    Utilities: called by _get_or_create_index().
    """
    for _ in range(INDEX_READY_CHECK_ATTEMPTS):
        try:
            index_info = client.describe_index(index_name)
            if index_info.get("status", {}).get("state") == "Ready":
                return
        except Exception:
            pass
        time.sleep(INDEX_READY_CHECK_SLEEP_SECONDS)


def get_or_create_index(embeddings):
    """
    Description: Finds the Pinecone index that matches the current
        embedding model, or creates one if it doesn't exist yet. This is
        the ONE shared function both the ingestion side (uploading new
        chunks) and the query side (the live server) need - keeping it in
        its own small file means the server never has to import the
        ingestion file (vector_store.py) just to get this one function.
    Inputs: embeddings (the embeddings model in use). Reads global
        config.PINECONE_API_KEY.
    Outputs: returns the index name (string). May create a new index in
        Pinecone as a side effect.
    Dependencies: calls _find_matching_index_name(),
        _wait_until_index_ready(); uses pinecone.Pinecone,
        pinecone.ServerlessSpec.
    Utilities: called by backend.vector_store._build_vector_db() and
        backend.chain_builder._build_retriever_from_existing_store().
    """
    client = Pinecone(api_key=config.PINECONE_API_KEY)
    matching_name, dimension = _find_matching_index_name(client, embeddings)

    if matching_name:
        return matching_name

    preferred_name = f"{config.PINECONE_INDEX_NAME}-{dimension}"
    client.create_index(
        name=preferred_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    _wait_until_index_ready(client, preferred_name)
    return preferred_name
def clear_index(index_name):
    """
    Description: Deletes EVERY vector in one Pinecone index (the index
        itself stays). Used once to remove old duplicate chunks.
    Inputs: index_name (string). Reads global config.PINECONE_API_KEY.
    Outputs: no return value. Prints a message if the index was already empty.
    Dependencies: uses pinecone.Pinecone.
    Utilities: called by reset_index.py.
    """
    client = Pinecone(api_key=config.PINECONE_API_KEY)
    index = client.Index(index_name)
    try:
        index.delete(delete_all=True)
    except Exception as error:
        print(f"Nothing to delete (index may already be empty): {error}")
def fetch_stored_hashes(index_name, ids):
    """
    Description: Asks Pinecone for the saved content code of each chunk id.
        This does not use the embedding API, so it costs no Gemini quota.
    Inputs: index_name (string), ids (list of strings). Reads globals
        config.PINECONE_API_KEY, CONTENT_HASH_KEY.
    Outputs: returns a dict {chunk_id: saved code or None}. Ids that are
        not in Pinecone are not in the dict. A chunk stored without a
        code (an older upload) gives None.
    Dependencies: uses pinecone.Pinecone.
    Utilities: called by backend.DatabaseBuilder.vector_store._keep_changed().
    """
    client = Pinecone(api_key=config.PINECONE_API_KEY)
    response = client.Index(index_name).fetch(ids=list(ids))
    return {
        chunk_id: (vector.metadata or {}).get(CONTENT_HASH_KEY)
        for chunk_id, vector in response.vectors.items()
    }