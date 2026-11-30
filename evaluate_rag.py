import argparse
import json
from pathlib import Path
from typing import Dict, List

from langchain_core.documents import Document

import config
from backend.chain_builder import _build_retriever_from_existing_store, retrieve_hybrid_docs
from backend.utils.bm25 import BM25Okapi
from backend.utils.query_utils import expand_institute_query
from backend.utils.reranker import filter_and_rerank_docs


BENCHMARK_QUERIES: List[Dict[str, object]] = [
    {
        "query": "When is the next bus from Nila to Sahyadri?",
        "expected_sources": [".pdf"],
        "expected_terms": ["nila", "sahyadri", "bus"],
    },
    {
        "query": "Who is the Director of IIT Palakkad?",
        "expected_sources": ["director"],
        "expected_terms": ["director", "seshadri"],
    },
    {
        "query": "What is the pin code and phone number in the IITPKD telephone directory?",
        "expected_sources": ["telephonedirectory", "contact-us"],
        "expected_terms": ["678623", "491"],
    },
    {
        "query": "Where can I find information about CDC placements and recruiters?",
        "expected_sources": ["cdc.iitpkd.ac.in"],
        "expected_terms": ["placement", "career", "cdc"],
    },
    {
        "query": "How to apply for postgraduate or PhD admissions at IITPKD?",
        "expected_sources": ["pgadmit.iitpkd.ac.in", "admissions"],
        "expected_terms": ["admission", "research", "postgraduate"],
    },
    {
        "query": "How do I reach IIT Palakkad campus?",
        "expected_sources": ["how-reach"],
        "expected_terms": ["palakkad", "reach", "kanjikode"],
    },
    {
        "query": "What central laboratory facilities and CIF instrumentation exist?",
        "expected_sources": ["central-labs", "cif.iitpkd.ac.in"],
        "expected_terms": ["lab", "facility", "instrument"],
    },
    {
        "query": "Who is the Chairman of the Board of Governors?",
        "expected_sources": ["chairman-board-governors"],
        "expected_terms": ["chairman", "governors", "board"],
    },
]


def _is_relevant(doc: Document, expected_sources: List[str], expected_terms: List[str]) -> bool:
    src = (doc.metadata.get("source") or "").lower()
    content = doc.page_content.lower()
    src_match = any(s in src for s in expected_sources)
    term_hits = sum(1 for t in expected_terms if t in content)
    return src_match and term_hits >= 1


def _score_rankings(results_per_query: List[List[Document]]) -> Dict[str, float]:
    n = len(BENCHMARK_QUERIES)
    hit_at_1 = 0
    recall_at_5 = 0
    mrr_total = 0.0

    for item, docs in zip(BENCHMARK_QUERIES, results_per_query):
        exp_src = item["expected_sources"]
        exp_terms = item["expected_terms"]

        first_rel_rank = None
        for idx, doc in enumerate(docs[:5]):
            if _is_relevant(doc, exp_src, exp_terms):
                if first_rel_rank is None:
                    first_rel_rank = idx + 1
                break

        if first_rel_rank == 1:
            hit_at_1 += 1
        if first_rel_rank is not None:
            recall_at_5 += 1
            mrr_total += 1.0 / first_rel_rank

    return {
        "hit@1": round(hit_at_1 / n, 3),
        "recall@5": round(recall_at_5 / n, 3),
        "mrr@5": round(mrr_total / n, 3),
    }


def run_evaluation(live: bool = False):
    corpus_path = config.PROJECT_ROOT / "data" / "chunks_corpus.json"
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found at {corpus_path}. Run update_database.py or sync from Pinecone first."
        )

    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in raw]
    bm25 = BM25Okapi([d.page_content for d in docs])

    bm25_raw_results = []
    bm25_reranked_results = []

    for item in BENCHMARK_QUERIES:
        q = str(item["query"])
        hits = bm25.get_top_n(q, n=25)
        raw_docs = [docs[i] for i, _ in hits]
        bm25_raw_results.append(raw_docs[:5])

        expanded = expand_institute_query(q)
        exp_hits = bm25.get_top_n(expanded, n=25)
        exp_docs = [docs[i] for i, _ in exp_hits]
        reranked = filter_and_rerank_docs(expanded, exp_docs, top_k=5)
        bm25_reranked_results.append(reranked)

    print("Evaluation Dataset:", len(BENCHMARK_QUERIES), "queries over", len(docs), "corpus chunks")
    print("BM25 Baseline:          ", _score_rankings(bm25_raw_results))
    print("BM25 + Expansion + MMR: ", _score_rankings(bm25_reranked_results))

    if live:
        dense_retriever = _build_retriever_from_existing_store()
        dense_results = []
        hybrid_results = []
        for item in BENCHMARK_QUERIES:
            q = str(item["query"])
            dense_results.append(dense_retriever.invoke(q)[:5])
            hybrid_results.append(retrieve_hybrid_docs(q, dense_retriever, top_k=5))
        print("Dense Pinecone Only:    ", _score_rankings(dense_results))
        print("Full Hybrid (BM25+Dense+RRF+MMR):", _score_rankings(hybrid_results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate IITPKD Helpbot retrieval quality.")
    parser.add_argument("--live", action="store_true", help="Also benchmark live Pinecone dense & hybrid paths.")
    args = parser.parse_args()
    run_evaluation(live=args.live)
