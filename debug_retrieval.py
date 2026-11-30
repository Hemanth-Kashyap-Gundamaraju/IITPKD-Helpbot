import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from pinecone import Pinecone
import config
from backend import chain_builder
from backend.utils.reranker import is_boilerplate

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
        new lines it has, whether boilerplate/junk filters would drop it, and a
        short preview.
    """
    source = chain_builder._get_source(doc)
    junk = chain_builder._is_junk_chunk(doc.page_content, source)
    boilerplate = is_boilerplate(doc.page_content, source)
    new_lines = doc.page_content.count("\n")
    preview = doc.page_content[:PREVIEW_CHARS].replace("\n", " | ")
    print(f"  junk={junk}  boilerplate={boilerplate}  new_lines={new_lines}  source={source}")
    print(f"    {preview}")


def debug_retrieval(query: str = TEST_QUESTION):
    """
    Description: Inspects Pinecone index stats, raw dense retrieval, and full
        Hybrid RAG (Dense + BM25 + RRF + MMR) output for a query.
    """
    print(f"Query: {query}\n")
    print("Indexes BEFORE search:")
    _print_indexes()

    retriever = chain_builder._build_retriever_from_existing_store()
    docs = retriever.invoke(query)
    print(f"\nDense search returned {len(docs)} chunks. First {CHUNKS_TO_SHOW}:")
    for doc in docs[:CHUNKS_TO_SHOW]:
        _print_chunk(doc)

    hybrid_docs = chain_builder.retrieve_hybrid_docs(query, retriever)
    print(f"\nHybrid RAG (BM25 + Dense + RRF + MMR) selected {len(hybrid_docs)} chunks:")
    for doc in hybrid_docs:
        _print_chunk(doc)

    print("\nIndexes AFTER search (a new one here means an empty index was just created):")
    _print_indexes()


if __name__ == "__main__":
    cli_query = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else TEST_QUESTION
    debug_retrieval(cli_query)