import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup

from backend.utils.bm25 import STOPWORDS
from backend.utils.query_utils import split_compound_query

HEADERS = {"User-Agent": "IITPKD-Helpbot/1.0 (https://iitpkd.ac.in)"}
_WEB_NOISE_TERMS = STOPWORDS | {"iit", "palakkad", "iitpkd", "indian", "institute", "technology"}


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
    q = re.sub(
        r"\b(ex|prev|previous|past|old)[\s-]+director\b",
        "former founding director",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(
        r"\b(ex|prev|previous|past|old)[\s-]+hod\b",
        "former Head of Department",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"\bavg\b", "average", q, flags=re.IGNORECASE)
    q = re.sub(r"\bcs\b", "Computer Science CSE", q, flags=re.IGNORECASE)
    q = re.sub(r"\bhod\b", "Head of Department", q, flags=re.IGNORECASE)
    q = re.sub(r"\bcdc\b", "Career Development Centre placement", q, flags=re.IGNORECASE)
    q = re.sub(r"\bcif\b", "Central Instrumentation Facility", q, flags=re.IGNORECASE)
    if "palakkad" not in q.lower():
        q = f"IIT Palakkad {q}"
    return q


def _fetch_page_excerpt(url: str, max_chars: int = 2800, timeout: int = 5, query: str = "") -> str:
    """Fetches a focused text excerpt from a web result URL centered on query matches."""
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

        start = 0
        if query:
            terms = [
                t for t in re.findall(r"\w+", query.lower())
                if len(t) >= 2 and t not in _WEB_NOISE_TERMS
            ]
            if terms:
                lower = text.lower()
                # Mini-IDF weighting: rare terms on the page (e.g. "head") outweigh repeated words
                term_weights = {t: 1.0 / max(1, lower.count(t)) for t in set(terms)}
                best_pos, best_score = 0, 0.0
                step = max(250, max_chars // 3)
                for pos in range(0, len(text), step):
                    window = lower[pos : pos + max_chars]
                    score = sum(w for t, w in term_weights.items() if t in window)
                    if score > best_score:
                        best_score = score
                        best_pos = pos
                if best_score > 0:
                    start = best_pos
                    if start > 0:
                        space_idx = text.find(" ", start)
                        if space_idx != -1 and space_idx - start < 40:
                            start = space_idx + 1

        end = start + max_chars
        if end >= len(text):
            return text[start:]
        cut = text.rfind(" ", start, end)
        return text[start:cut] if cut > start else text[start:end]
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


def _search_duckduckgo(search_q: str, limit: int, timeout: float) -> List[Dict[str, str]]:
    found: List[Dict[str, str]] = []
    seen = set()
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
                if url and snippet and "duckduckgo.com" not in url and url not in seen:
                    seen.add(url)
                    found.append({"title": title, "url": url, "snippet": snippet, "excerpt": ""})
                if len(found) >= limit:
                    break
    except Exception:
        pass
    return found


def search_iitpkd_web(
    query: str,
    max_results: int = 5,
    fetch_pages: bool = True,
    timeout: float = 6.0,
) -> List[Dict[str, str]]:
    """
    Corrective RAG (CRAG) multi-website search running DuckDuckGo HTML search
    and Wikipedia API concurrently, followed by focused page excerpt extraction.
    """
    sub_clauses = split_compound_query(query)
    if len(sub_clauses) > 1:
        sub_queries = [_normalize_web_query(c) for c in sub_clauses[:2]]
        per_limit = max(2, max_results // len(sub_queries))
    else:
        sub_queries = [_normalize_web_query(query)]
        per_limit = max_results

    primary_search_q = _normalize_web_query(query)
    results: List[Dict[str, str]] = []
    seen_urls = set()

    with ThreadPoolExecutor(max_workers=len(sub_queries) + 1) as pool:
        ddg_futures = [pool.submit(_search_duckduckgo, sq, per_limit, timeout) for sq in sub_queries]
        wiki_future = pool.submit(_search_wikipedia, primary_search_q, 4)
        for fut in ddg_futures:
            for item in fut.result():
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    results.append(item)
        for w_hit in wiki_future.result():
            if w_hit["url"] not in seen_urls:
                seen_urls.add(w_hit["url"])
                results.append(w_hit)

    if fetch_pages and results:
        targets = [r for r in results[:4] if not r.get("excerpt")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            excerpts = list(
                pool.map(
                    lambda u: _fetch_page_excerpt(u, max_chars=2800, timeout=5, query=primary_search_q),
                    [t["url"] for t in targets],
                )
            )
        for res, exc in zip(targets, excerpts):
            if exc:
                res["excerpt"] = exc

    return results[: max_results + 1]
