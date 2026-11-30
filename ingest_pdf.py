
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

import config
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from backend.utils.chunk_id_utils import attach_content_hashes, build_chunk_ids
from backend.utils.embeddings_utils import get_embeddings
from backend.utils.pinecone_index_utils import get_or_create_index
from backend.utils.corpus_utils import sync_documents_into_corpus




def ingest_pdf(pdf_path_or_url: str):
    """Loads PDF pages and upserts them with deterministic IDs into Pinecone + local corpus."""
    print(f"[INFO] Loading PDF from: {pdf_path_or_url}...")
    try:
        loader = PyPDFLoader(pdf_path_or_url)
        documents = [d for d in loader.load() if d.page_content and d.page_content.strip()]
    except Exception as e:
        print(f"[ERROR] Failed to load PDF: {e}")
        sys.exit(1)

    print(f"[INFO] Extracted {len(documents)} pages from PDF.")

    embeddings = get_embeddings()
    index_name = get_or_create_index(embeddings)
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    attach_content_hashes(documents)
    chunk_ids = build_chunk_ids(documents)

    print("[INFO] Uploading PDF pages to Pinecone index...")
    vector_store.add_documents(documents, ids=chunk_ids)
    sync_documents_into_corpus(documents)
    print("[INFO] PDF ingestion completed successfully.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest_pdf.py <URL_or_path_to_pdf>")
        sys.exit(1)

    ingest_pdf(sys.argv[1])
