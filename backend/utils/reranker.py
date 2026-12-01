import re
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.utils.bm25 import STOPWORDS

# Ubiquitous domain terms that appear on nearly every page and shouldn't dominate reranking
LOW_DISCRIMINATION_TERMS: Set[str] = {
    "iit", "palakkad", "iitpkd", "indian", "institute", "technology", "campus", "kerala",
}


def reciprocal_rank_fusion(
    ranked_lists: List[List[Any]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[Tuple[Any, float]]:
    """
    Combines rankings from multiple retrieval paths (e.g. dense vector and sparse BM25)
    using weighted Reciprocal Rank Fusion: RRF(d) = sum_m w_m / (k + rank_m(d)).
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: Dict[Any, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, item in enumerate(ranked):
            key = getattr(item, "page_content", item)
            scores[key] = scores.get(key, 0.0) + weight / (k + (rank + 1))

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def is_boilerplate(content: str, source: str = "") -> bool:
    """
    Filters repetitive navigation bars and sparse header/footer menus.
    PDFs (e.g. bus timetables, academic calendars) are whitelisted to preserve tables.
    """
    if source.lower().endswith(".pdf"):
        return False

    lines = [line.strip() for line in content.split("\n") if line.strip()]
    if not lines:
        return True

    if "Englishहिन्दी" in content:
        return True

    if ("Footer Menu First" in content or "Top menu bar" in content) and content.count(".") <= 1:
        return True

    words = re.findall(r"\w+", content)
    digits_count = len(re.findall(r"\d", content))
    # Tabular directories, phone lists, fees, and timetables have high digit/email density
    if digits_count >= 8 or "@" in content:
        return False

    if len(words) < 8 and len(lines) > 3:
        return True

    if len(lines) > 15 and (len(words) / max(len(lines), 1)) < 3.0:
        return True

    return False


def _token_set(text: str, strip_stopwords: bool = False) -> Set[str]:
    tokens = set(re.findall(r"\w+", text.lower()))
    if strip_stopwords:
        return {t for t in tokens if t not in STOPWORDS}
    return tokens


def score_content_relevance(
    query: str,
    content: str,
    source: str = "",
    title: str = "",
) -> float:
    """
    Cross-relevance scorer emphasizing discriminative non-stopword query terms,
    exact phrase match, and URL/title lexical alignment.
    """
    q_tokens = _token_set(query, strip_stopwords=True)
    if not q_tokens:
        q_tokens = _token_set(query, strip_stopwords=False)
    if not q_tokens:
        return 0.0

    discriminative = [t for t in q_tokens if t not in LOW_DISCRIMINATION_TERMS]
    target_tokens = discriminative if discriminative else list(q_tokens)

    c_lower = content.lower()
    c_tokens = _token_set(content, strip_stopwords=False)
    matches = sum(1 for t in target_tokens if t in c_tokens or (len(t) >= 4 and t in c_lower))
    coverage = matches / len(target_tokens)

    phrase_bonus = 1.2 if len(query.strip()) > 3 and query.lower().strip() in c_lower else 0.0

    meta_text = f"{source} {title}".lower()
    meta_matches = sum(1 for t in target_tokens if len(t) > 2 and t in meta_text)
    meta_bonus = min(0.8, 0.4 * meta_matches)

    return coverage + phrase_bonus + meta_bonus


def _jaccard_similarity(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union_len = len(tokens_a | tokens_b)
    return len(tokens_a & tokens_b) / union_len if union_len else 0.0


def filter_and_rerank_docs(
    query: str,
    docs: List[Any],
    top_k: int = 7,
    diversity_lambda: float = 0.78,
) -> List[Any]:
    """
    Removes boilerplate and near-duplicate headers, scores relevance, and applies
    Maximal Marginal Relevance (MMR) greedy selection for diverse final context.
    """
    candidates = []
    seen_sigs = set()

    for rank, doc in enumerate(docs):
        content = getattr(doc, "page_content", str(doc))
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("source", "")
        title = metadata.get("title", "")

        # Build deduplication signature from the chunk body/tail rather than the first
        # words alone, because pages across the same subdomain often share an identical
        # multi-word site header before distinct page content begins.
        words = content.split()
        sig = " ".join(words[30:55] + words[-25:]) if len(words) > 45 else " ".join(words)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        if is_boilerplate(content, source):
            continue

        rel_score = score_content_relevance(query, content, source=source, title=title)
        rank_weight = 1.0 / (rank + 1)
        base_score = (rel_score * 2.0) + rank_weight
        candidates.append((base_score, _token_set(content), doc))

    if not candidates or top_k <= 0:
        return []

    max_base = max(c[0] for c in candidates) or 1.0
    selected: List[Tuple[Set[str], Any]] = []
    remaining = list(candidates)

    while remaining and len(selected) < top_k:
        best_idx = 0
        best_mmr = float("-inf")

        for i, (base_score, tok_set, _) in enumerate(remaining):
            norm_rel = base_score / max_base
            if not selected:
                mmr_score = norm_rel
            else:
                max_sim = max(_jaccard_similarity(tok_set, s_tok) for s_tok, _ in selected)
                mmr_score = (diversity_lambda * norm_rel) - ((1.0 - diversity_lambda) * max_sim)

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = i

        _, chosen_toks, chosen_doc = remaining.pop(best_idx)
        selected.append((chosen_toks, chosen_doc))

    return [doc for _, doc in selected]
