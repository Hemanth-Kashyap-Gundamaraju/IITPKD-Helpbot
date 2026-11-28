from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from pinecone import Pinecone
import config
from backend import chain_builder

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
TEST_QUESTION = "who is the director"
PREVIEW_CHARS = 150
CHUNKS_TO_SHOW = 5


def _print_indexes():
    """
    Description: Prints every Pinecone index with its vector size and how
        many chunks it holds. Only reads, never creates anything.
    Inputs: none. Reads global config.PINECONE_API_KEY.
    Outputs: no return value. Prints to the terminal.
    Dependencies: uses pinecone.Pinecone.
    Utilities: called by debug_retrieval().
    """
    client = Pinecone(api_key=config.PINECONE_API_KEY)
    for item in client.list_indexes():
        name = item["name"]
        dimension = client.describe_index(name).get("dimension")
        count = client.Index(name).describe_index_stats()["total_vector_count"]
        print(f"  index={name}  dimension={dimension}  chunks={count}")


def _print_chunk(doc):
    """
    Description: Prints one retrieved chunk: where it came from, how many
        new lines it has, whether the junk filter would drop it, and a
        short preview.
    Inputs: doc (Document). Reads globals PREVIEW_CHARS.
    Outputs: no return value. Prints to the terminal.
    Dependencies: calls chain_builder._get_source(), chain_builder._is_junk_chunk().
    Utilities: called by debug_retrieval().
    """
    source = chain_builder._get_source(doc)
    junk = chain_builder._is_junk_chunk(doc.page_content, source)
    new_lines = doc.page_content.count("\n")
    preview = doc.page_content[:PREVIEW_CHARS].replace("\n", " | ")
    print(f"  junk={junk}  new_lines={new_lines}  source={source}")
    print(f"    {preview}")


def debug_retrieval():
    """
    Description: Shows what is in Pinecone and what the search returns for
        one test question, so we can see where the answer gets lost.
    Inputs: none. Reads global TEST_QUESTION, CHUNKS_TO_SHOW.
    Outputs: no return value. Prints to the terminal.
    Dependencies: calls _print_indexes(), _print_chunk(),
        chain_builder._build_retriever_from_existing_store(),
        chain_builder.format_docs().
    Utilities: run directly with `python debug_retrieval.py`.
    """
    print("Indexes BEFORE search:")
    _print_indexes()

    retriever = chain_builder._build_retriever_from_existing_store()
    docs = retriever.invoke(TEST_QUESTION)
    print(f"\nSearch returned {len(docs)} chunks. First {CHUNKS_TO_SHOW}:")
    for doc in docs[:CHUNKS_TO_SHOW]:
        _print_chunk(doc)

    clean_text = chain_builder.format_docs(docs)
    print(f"\nChunks left after the junk filter: {clean_text.count('Content:')}")

    print("\nIndexes AFTER search (a new one here means an empty index was just created):")
    _print_indexes()


if __name__ == "__main__":
    debug_retrieval()