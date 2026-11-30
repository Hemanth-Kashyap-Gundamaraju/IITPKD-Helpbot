from langchain_community.document_loaders import WebBaseLoader
import config
from backend.utils.link_discovery import LinkDiscoverer
from backend.DatabaseBuilder.text_cleaning import clean_scraped_documents


def scrape_target_pages():
    """
    Crawls internal website links starting from SCRAPER_BASE_URL, combines them
    with priority TARGET_URLS (e.g., placements, hostels, MME, admissions), loads
    page contents, and strips navigation boilerplate.
    """
    discoverer = LinkDiscoverer(max_pages=config.SCRAPER_TARGET_MAX_PAGES)
    discovered = discoverer.crawl()

    # Merge explicit high-priority campus URLs without duplicates, preserving order
    target_urls = []
    seen = set()
    for url in list(getattr(config, "TARGET_URLS", [])) + list(discovered):
        normalized = url.rstrip("/")
        if normalized and normalized not in seen:
            seen.add(normalized)
            target_urls.append(url)

    raw_documents = []
    for url in target_urls:
        try:
            loader = WebBaseLoader(web_paths=[url])
            raw_documents.extend(loader.load())
        except Exception as e:
            print(f"[WARN] Failed to load {url}: {e}")

    print(
        f"[INFO] Scraped {len(raw_documents)} documents from "
        f"{len(target_urls)} unique internal links."
    )
    return clean_scraped_documents(raw_documents)
