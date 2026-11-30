import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "IITPKD-Helpbot/1.0 (https://iitpkd.ac.in)"}


def _clean_ddg_url(href: str) -> str:
    if "uddg=" in href:
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


def _normalize_web_query(query: str) -> str:
    q = re.sub(r"\biitpkd\b", "IIT Palakkad", query, flags=re.IGNORECASE)
    q = re.sub(r"\b(ex|prev)\s+director\b", "former founding director", q, flags=re.IGNORECASE)
    q = re.sub(r"\bavg\b", "average", q, flags=re.IGNORECASE)
    if "palakkad" not in q.lower():
        q = f"IIT Palakkad {q}"
    return q


def _fetch_page_excerpt(url: str, max_chars: int = 2400, timeout: int = 5) -> str:
    """Fetches a clean text excerpt from a web result URL (skipping binary PDFs)."""
    if url.lower().endswith(".pdf"):
        return ""
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
        if not r.ok or "text/html" not in r.headers.get("Content-Type", ""):
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        if len(text) <= max_chars:
            return text
        cut = text.rfind(" ", 0, max_chars)
        return text[:cut] if cut > 0 else text[:max_chars]
    except Exception:
        return ""


def _search_wikipedia(search_q: str, timeout: int = 5) -> List[Dict[str, str]]:
    """Queries Wikipedia API for factual institute history/leadership fallback."""
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": search_q,
                "srlimit": 2,
                "format": "json",
            },
            headers=HEADERS,
            timeout=timeout,
        )
        if not r.ok:
            return []
        hits = []
        for item in r.json().get("query", {}).get("search", []):
            title = item.get("title", "")
            snippet = BeautifulSoup(item.get("snippet", ""), "html.parser").get_text(" ", strip=True)
            if title and "palakkad" in (title + " " + snippet).lower():
                url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                hits.append({"title": f"{title} - Wikipedia", "url": url, "snippet": snippet, "excerpt": ""})
        return hits
    except Exception:
        return []


def search_iitpkd_web(
    query: str,
    max_results: int = 4,
    fetch_pages: bool = True,
    timeout: int = 7,
) -> List[Dict[str, str]]:
    """
    Corrective RAG (CRAG) multi-website search combining DuckDuckGo HTML search,
    Wikipedia API fallback, and live page excerpt extraction.
    """
    search_q = _normalize_web_query(query)
    results: List[Dict[str, str]] = []
    seen_urls = set()

    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": search_q},
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
            timeout=timeout,
        )
        if resp.ok:
            soup = BeautifulSoup(resp.text, "html.parser")
            for item in soup.select(".result"):
                anchor = item.select_one(".result__a")
                snippet_el = item.select_one(".result__snippet")
                if not anchor or not snippet_el:
                    continue
                url = _clean_ddg_url(anchor.get("href", ""))
                title = anchor.get_text(" ", strip=True)
                snippet = snippet_el.get_text(" ", strip=True)
                if url and snippet and "duckduckgo.com" not in url and url not in seen_urls:
                    seen_urls.add(url)
                    results.append({"title": title, "url": url, "snippet": snippet, "excerpt": ""})
                if len(results) >= max_results:
                    break
    except Exception:
        pass

    for w_hit in _search_wikipedia(search_q):
        if w_hit["url"] not in seen_urls:
            seen_urls.add(w_hit["url"])
            results.append(w_hit)

    if fetch_pages and results:
        targets = [r for r in results[:3] if not r.get("excerpt")]
        with ThreadPoolExecutor(max_workers=3) as pool:
            excerpts = list(pool.map(_fetch_page_excerpt, [t["url"] for t in targets]))
        for res, exc in zip(targets, excerpts):
            if exc:
                res["excerpt"] = exc

    return results[: max_results + 1]
