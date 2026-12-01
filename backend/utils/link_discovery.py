from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
import config


class LinkDiscoverer:
    """Crawls internal website links, restricting traversal to the base domain."""

    def __init__(self, base_url=None, max_pages=None):
        self.base_url = base_url or config.SCRAPER_BASE_URL
        self.max_pages = max_pages or config.SCRAPER_DISCOVERY_MAX_PAGES
        self.base_domain = urlparse(self.base_url).netloc
        self.discovered_urls = {self.base_url}
        self.urls_to_crawl = [self.base_url]
        self.visited_urls = set()

    def _is_worth_crawling(self, full_url: str) -> bool:
        parsed = urlparse(full_url)
        if parsed.scheme not in ("http", "https"):
            return False
        netloc = parsed.netloc.lower()
        if netloc != self.base_domain and not netloc.endswith("." + self.base_domain):
            return False
        path_lower = parsed.path.lower()
        if full_url.lower().endswith(config.SCRAPER_SKIP_EXTENSIONS) or path_lower.endswith(config.SCRAPER_SKIP_EXTENSIONS):
            return False
        if any(skip in path_lower for skip in ("/user/login", "/wp-login", "/wp-admin")):
            return False
        if full_url in self.discovered_urls:
            return False
        return len(self.discovered_urls) < self.max_pages

    def _extract_links_from_page(self, page_url: str):
        response = requests.get(
            page_url,
            headers=config.SCRAPER_HEADERS,
            timeout=config.SCRAPER_REQUEST_TIMEOUT,
        )
        if response.status_code != 200:
            return
        if "text/html" not in response.headers.get("Content-Type", ""):
            return

        soup = BeautifulSoup(response.text, "html.parser")
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"].strip()
            if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
                continue
            full_url = urljoin(page_url, href).split("#")[0].rstrip("/")
            if self._is_worth_crawling(full_url):
                self.discovered_urls.add(full_url)
                self.urls_to_crawl.append(full_url)
                self.visited_urls.add(full_url)

    def crawl(self):
        print(f"[INFO] Scanning {self.base_url} for internal links...")
        try:
            while self.urls_to_crawl and len(self.discovered_urls) < self.max_pages:
                current_url = self.urls_to_crawl.pop(0)
                self._extract_links_from_page(current_url)
        except Exception as e:
            print(f"[WARN] Error during link discovery: {e}")

        print(f"[INFO] Discovered {len(self.discovered_urls)} unique internal links.")
        return list(self.discovered_urls)