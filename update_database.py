from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from backend.DatabaseBuilder.Webscraping import scraper
from backend.DatabaseBuilder import vector_store
from backend.DatabaseBuilder.vector_store import QuotaExhaustedError


def update_database():
    """Scrapes target website pages, chunks content, and syncs Pinecone + local BM25 corpus."""
    print("[INFO] Scraping target pages from IITPKD website...")
    documents = scraper.scrape_target_pages()

    if not documents:
        print("[ERROR] No scraped documents returned. Ingestion aborted.")
        return None

    print(f"[INFO] Scraped {len(documents)} pages. Processing chunks and embeddings...")
    try:
        retriever = vector_store.initialize_vector_db(documents)
    except QuotaExhaustedError as error:
        print(error)
        return None

    if retriever is None:
        print("[ERROR] Vector database update failed.")
    else:
        print("[INFO] Vector database and local corpus updated successfully.")

    return retriever


if __name__ == "__main__":
    update_database()
