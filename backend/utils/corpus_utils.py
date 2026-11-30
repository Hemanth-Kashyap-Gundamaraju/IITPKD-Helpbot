import json
import config

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
CORPUS_FOLDER_NAME = "data"
CORPUS_FILE_NAME = "chunks_corpus.json"
CORPUS_ENCODING = "utf-8"
JSON_INDENT = 2

PAGE_CONTENT_KEY = "page_content"
METADATA_KEY = "metadata"
SOURCE_METADATA_KEY = "source"

SYNC_DONE_MESSAGE = "[INFO] Synced {count} chunks into local corpus ({total} total)."
SYNC_FAILED_MESSAGE = "[WARN] Could not update local corpus: {error}"


def get_corpus_path():
    """
    Description: Gives the path of the local corpus file. It is built
        each time it is called (not when the file is imported), so tests
        can point config.PROJECT_ROOT to a temporary folder.
    Inputs: none. Reads globals config.PROJECT_ROOT, CORPUS_FOLDER_NAME,
        CORPUS_FILE_NAME.
    Outputs: returns a Path.
    Dependencies: none.
    Utilities: called by sync_documents_into_corpus().
    """
    return config.PROJECT_ROOT / CORPUS_FOLDER_NAME / CORPUS_FILE_NAME


def _load_corpus(corpus_path):
    """
    Description: Reads the saved corpus. A missing file gives an empty list.
        A broken file raises an error on purpose, so we never overwrite
        data we could not read.
    Inputs: corpus_path (Path). Reads global CORPUS_ENCODING.
    Outputs: returns a list of dicts.
    Dependencies: uses json.
    Utilities: called by sync_documents_into_corpus().
    """
    if not corpus_path.exists():
        return []
    with open(corpus_path, "r", encoding=CORPUS_ENCODING) as corpus_file:
        return json.load(corpus_file)


def _get_item_source(item):
    """
    Description: Reads the page address of one saved corpus item.
    Inputs: item (dict). Reads globals METADATA_KEY, SOURCE_METADATA_KEY.
    Outputs: returns a string, or None if the item has no source.
    Dependencies: none.
    Utilities: called by _keep_other_sources().
    """
    return (item.get(METADATA_KEY) or {}).get(SOURCE_METADATA_KEY)


def _collect_sources(documents):
    """
    Description: Collects the page addresses found in the new documents.
        Documents without a source are ignored.
    Inputs: documents (list of Document objects). Reads global
        SOURCE_METADATA_KEY.
    Outputs: returns a set of strings.
    Dependencies: none.
    Utilities: called by sync_documents_into_corpus().
    """
    sources = set()
    for doc in documents:
        source = (doc.metadata or {}).get(SOURCE_METADATA_KEY)
        if source:
            sources.add(source)
    return sources


def _keep_other_sources(existing_items, new_sources):
    """
    Description: Keeps only the old items whose page is NOT being replaced.
        This is what protects the PDF pages when the website is re-synced.
    Inputs: existing_items (list of dicts), new_sources (set of strings).
    Outputs: returns a new list. The input list is not changed.
    Dependencies: calls _get_item_source().
    Utilities: called by sync_documents_into_corpus().
    """
    return [
        item for item in existing_items
        if _get_item_source(item) not in new_sources
    ]


def _document_to_item(doc):
    """
    Description: Turns one Document into the dict we save in the JSON file.
    Inputs: doc (Document). Reads globals PAGE_CONTENT_KEY, METADATA_KEY.
    Outputs: returns a dict.
    Dependencies: none.
    Utilities: called by sync_documents_into_corpus().
    """
    return {PAGE_CONTENT_KEY: doc.page_content, METADATA_KEY: doc.metadata}


def _save_corpus(corpus_path, items):
    """
    Description: Writes the corpus to disk, creating the folder if needed.
    Inputs: corpus_path (Path), items (list of dicts). Reads globals
        CORPUS_ENCODING, JSON_INDENT.
    Outputs: no return value. Writes a file.
    Dependencies: uses json.
    Utilities: called by sync_documents_into_corpus().
    """
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with open(corpus_path, "w", encoding=CORPUS_ENCODING) as corpus_file:
        json.dump(items, corpus_file, indent=JSON_INDENT, ensure_ascii=False)


def sync_documents_into_corpus(documents):
    """
    Description: Adds new documents to the local corpus. Old chunks of the
        SAME pages are replaced. Chunks of other pages stay. A failure
        only prints a warning, so ingestion never crashes because of it.
    Inputs: documents (list of Document objects). Reads globals
        SYNC_DONE_MESSAGE, SYNC_FAILED_MESSAGE.
    Outputs: no return value. Changes the corpus file.
    Dependencies: calls get_corpus_path(), _load_corpus(),
        _collect_sources(), _keep_other_sources(), _document_to_item(),
        _save_corpus().
    Utilities: called by backend.DatabaseBuilder.vector_store
        ._persist_corpus_locally() and ingest_pdf.ingest_pdf().
    """
    try:
        corpus_path = get_corpus_path()
        kept_items = _keep_other_sources(
            _load_corpus(corpus_path), _collect_sources(documents)
        )
        all_items = kept_items + [_document_to_item(doc) for doc in documents]
        _save_corpus(corpus_path, all_items)
        print(SYNC_DONE_MESSAGE.format(count=len(documents), total=len(all_items)))
    except Exception as error:
        print(SYNC_FAILED_MESSAGE.format(error=error))