from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
# Try to split at blank lines first, then single lines, then words.
CHUNK_SEPARATORS = ["\n\n", "\n", " ", ""]

# A chunk shorter than this (after trimming) carries no real information.
MIN_CHUNK_CHARACTERS = 50

# WebBaseLoader saves the page title under this metadata key.
TITLE_METADATA_KEY = "title"

# The line we put at the top of every chunk so it remembers its page.
TITLE_HEADER_TEMPLATE = "Page: {title}\n"


def _build_text_splitter():
    """
    Description: Creates the text splitter with the chunk size, overlap and
        separators of this project.
    Inputs: none. Reads globals config.CHUNK_SIZE, config.CHUNK_OVERLAP,
        CHUNK_SEPARATORS.
    Outputs: returns a RecursiveCharacterTextSplitter.
    Dependencies: uses langchain_text_splitters.RecursiveCharacterTextSplitter.
    Utilities: called by chunk_documents().
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=CHUNK_SEPARATORS,
    )


def _is_long_enough(chunk):
    """
    Description: Checks that a chunk has enough real text to be useful.
    Inputs: chunk (Document). Reads global MIN_CHUNK_CHARACTERS.
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by _remove_tiny_chunks().
    """
    return len(chunk.page_content.strip()) >= MIN_CHUNK_CHARACTERS


def _remove_tiny_chunks(chunks):
    """
    Description: Drops chunks that are too short to carry information.
    Inputs: chunks (list of Document objects).
    Outputs: returns a new list. The input list is not changed.
    Dependencies: calls _is_long_enough().
    Utilities: called by chunk_documents().
    """
    return [chunk for chunk in chunks if _is_long_enough(chunk)]


def _get_page_title(chunk):
    """
    Description: Reads the page title saved in a chunk's metadata.
    Inputs: chunk (Document). Reads global TITLE_METADATA_KEY.
    Outputs: returns the title string, or "" if there is none.
    Dependencies: none.
    Utilities: called by _add_page_title().
    """
    return (chunk.metadata.get(TITLE_METADATA_KEY) or "").strip()


def _add_page_title(chunk):
    """
    Description: Puts the page title at the top of one chunk's text, so the
        chunk remembers which page it came from. Chunks without a title
        are left alone.
    Inputs: chunk (Document). Reads global TITLE_HEADER_TEMPLATE.
    Outputs: returns the same chunk, with page_content changed.
    Dependencies: calls _get_page_title().
    Utilities: called by _add_page_titles().
    """
    title = _get_page_title(chunk)
    if title:
        chunk.page_content = TITLE_HEADER_TEMPLATE.format(title=title) + chunk.page_content
    return chunk


def _add_page_titles(chunks):
    """
    Description: Adds the page title header to every chunk in the list.
    Inputs: chunks (list of Document objects).
    Outputs: returns the same list, with each chunk's page_content changed.
    Dependencies: calls _add_page_title().
    Utilities: called by chunk_documents().
    """
    return [_add_page_title(chunk) for chunk in chunks]


def chunk_documents(raw_docs):
    """
    Description: Splits scraped documents into smaller text chunks ready
        for embedding. It splits the text, drops tiny chunks, then puts the
        page title at the top of each chunk. Same input always gives the
        same output. Shared by the Pinecone ingestion path so the chunk
        settings only need to be tuned in one place.
    Inputs: raw_docs (list of Document objects). Reads globals
        config.CHUNK_SIZE, config.CHUNK_OVERLAP (through its helpers).
    Outputs: returns a list of chunked Document objects.
    Dependencies: calls _build_text_splitter(), _remove_tiny_chunks(),
        _add_page_titles().
    Utilities: called by backend.DatabaseBuilder.vector_store.initialize_vector_db().
    """
    text_splitter = _build_text_splitter()
    chunks = text_splitter.split_documents(raw_docs)
    chunks = _remove_tiny_chunks(chunks)
    return _add_page_titles(chunks)