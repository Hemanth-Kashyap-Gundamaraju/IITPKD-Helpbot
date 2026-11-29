import hashlib

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
ID_HASH_LENGTH = 16               # how many characters of the hash we keep
ID_SEPARATOR = "-"                # goes between the hash and the chunk number
SOURCE_METADATA_KEY = "source"    # where a chunk stores its page address
UNKNOWN_SOURCE_LABEL = "unknown-source"
FIRST_CHUNK_NUMBER = 0
CONTENT_HASH_KEY = "content_hash"    # name of the field saved with each chunk in Pinecone

def _get_source(chunk):
    """
    Description: Reads the page address (URL or file path) a chunk came from.
    Inputs: chunk (Document). Reads globals SOURCE_METADATA_KEY,
        UNKNOWN_SOURCE_LABEL.
    Outputs: returns a string.
    Dependencies: none.
    Utilities: called by build_chunk_ids().
    """
    return chunk.metadata.get(SOURCE_METADATA_KEY, UNKNOWN_SOURCE_LABEL)


def _hash_text(text):
    """
    Description: Turns any text into a short fixed code. The same text
        always gives the same code, and a changed text gives a new code.
    Inputs: text (string). Reads global ID_HASH_LENGTH.
    Outputs: returns a string.
    Dependencies: uses hashlib.sha256.
    Utilities: called by _hash_source() and build_content_hash().
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:ID_HASH_LENGTH]


def _hash_source(source):
    """
    Description: Turns a page address into a short fixed code (used in chunk ids).
    Inputs: source (string).
    Outputs: returns a string.
    Dependencies: calls _hash_text().
    Utilities: called by build_chunk_ids().
    """
    return _hash_text(source)

def _make_chunk_id(source_hash, chunk_number):
    """
    Description: Joins the source code and the chunk number into one id.
    Inputs: source_hash (string), chunk_number (int). Reads global ID_SEPARATOR.
    Outputs: returns a string like "a1b2c3d4e5f60718-0".
    Dependencies: none.
    Utilities: called by build_chunk_ids().
    """
    return f"{source_hash}{ID_SEPARATOR}{chunk_number}"


def build_chunk_ids(chunks):
    """
    Description: Gives every chunk a stable id. Chunks from the same page
        are numbered 0, 1, 2... in the order they appear, so running the
        same ingestion twice produces the same ids (and Pinecone replaces
        the old chunks instead of adding copies).
    Inputs: chunks (list of Document objects). Reads global FIRST_CHUNK_NUMBER.
    Outputs: returns a list of id strings, same length and order as chunks.
    Dependencies: calls _get_source(), _hash_source(), _make_chunk_id().
    Utilities: called by backend.DatabaseBuilder.vector_store._build_vector_db()
        and ingest_pdf.ingest_pdf().
    """
    next_number_by_source = {}
    chunk_ids = []

    for chunk in chunks:
        source = _get_source(chunk)
        chunk_number = next_number_by_source.get(source, FIRST_CHUNK_NUMBER)
        next_number_by_source[source] = chunk_number + 1
        chunk_ids.append(_make_chunk_id(_hash_source(source), chunk_number))

    return chunk_ids
def build_content_hash(text):
    """
    Description: Makes the "content code" of one chunk's text. If the page
        text changes even a little, the code changes.
    Inputs: text (string).
    Outputs: returns a string.
    Dependencies: calls _hash_text().
    Utilities: called by attach_content_hashes() and the vector_store skip check.
    """
    return _hash_text(text)


def attach_content_hashes(chunks):
    """
    Description: Saves each chunk's content code inside its metadata, so it
        is stored in Pinecone together with the chunk.
    Inputs: chunks (list of Document objects). Reads global CONTENT_HASH_KEY.
    Outputs: returns the same list, with metadata changed on every chunk.
    Dependencies: calls build_content_hash().
    Utilities: called by backend.DatabaseBuilder.vector_store._build_vector_db().
    """
    for chunk in chunks:
        chunk.metadata[CONTENT_HASH_KEY] = build_content_hash(chunk.page_content)
    return chunks