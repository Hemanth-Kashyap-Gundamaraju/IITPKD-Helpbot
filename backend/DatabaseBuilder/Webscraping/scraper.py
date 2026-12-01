from concurrent.futures import ThreadPoolExecutor
from langchain_community.document_loaders import WebBaseLoader
import config
from backend.utils.link_discovery import LinkDiscoverer
from backend.DatabaseBuilder.text_cleaning import clean_scraped_documents


def _load_one_url(url: str):
    try:
        return WebBaseLoader(web_paths=[url]).load()
    except Exception as e:
        print(f"[WARN] Failed to load {url}: {e}")
        return []


def scrape_target_pages():
    """
    Crawls internal links starting from each root in ECOSYSTEM_SITE_ROOTS
    (IIT Palakkad main portal, departments, MFSDSAI, CDC, CIF, ICSR, TECHIN,
    IPTIF, etc.), combines them with priority TARGET_URLS, loads pages
    concurrently, and strips navigation boilerplate.
    """
    roots = list(getattr(config, "ECOSYSTEM_SITE_ROOTS", [config.SCRAPER_BASE_URL]))
    site_limit = int(getattr(config, "SCRAPER_SITE_MAX_PAGES", 25))

    discovered = []
    for root in roots:
        limit = config.SCRAPER_TARGET_MAX_PAGES if root.rstrip("/") == config.SCRAPER_BASE_URL.rstrip("/") else site_limit
        try:
            discoverer = LinkDiscoverer(base_url=root, max_pages=limit)
            discovered.extend(discoverer.crawl())
        except Exception as e:
            print(f"[WARN] Site discovery failed for {root}: {e}")

    # Merge explicit high-priority campus URLs without duplicates, preserving order
    target_urls = []
    seen = set()
    for url in list(getattr(config, "TARGET_URLS", [])) + discovered:
        normalized = url.rstrip("/")
        if normalized and normalized not in seen:
            seen.add(normalized)
            target_urls.append(url)

    raw_documents = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for docs in pool.map(_load_one_url, target_urls):
            raw_documents.extend(docs)

    print(
        f"[INFO] Scraped {len(raw_documents)} documents from "
        f"{len(target_urls)} unique ecosystem links across {len(roots)} root sites."
    )
    return clean_scraped_documents(raw_documents)
