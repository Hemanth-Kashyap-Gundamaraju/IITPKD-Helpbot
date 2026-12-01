import json
import threading
from operator import itemgetter
from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore

import config
from backend.utils.bm25 import BM25Okapi
from backend.utils.embeddings_utils import get_embeddings
from backend.utils.pinecone_index_utils import get_or_create_index
from backend.utils.query_utils import expand_institute_query, split_compound_query
from backend.utils.reranker import filter_and_rerank_docs, is_boilerplate, reciprocal_rank_fusion
from backend.utils.time_utils import get_current_time

NO_ANSWER_FALLBACK_MESSAGE = (
    "I don't have verified information about that from the IIT Palakkad website."
)

JUNK_NEWLINE_LIMIT = 15            # a chunk with more new lines than this is a menu
JUNK_MARKER_TEXT = "Englishहिन्दी"   # language-switch text found in junk chunks
PDF_EXTENSION = ".pdf"
UNKNOWN_SOURCE_LABEL = "Unknown Source"
CHUNK_SEPARATOR = "\n\n---\n\n"

RAG_PROMPT_TEMPLATE = f"""
You are the helpful student assistant for IIT Palakkad (Indian Institute of Technology Palakkad).
Answer the user's question directly in a natural, conversational, concise tone using the context below.

Guidelines:
1. For factual queries (bus timings, faculty, admissions, placements, fees, regulations, deadlines, campus distances), rely strictly on the provided context. If the answer is completely missing OR the context only covers a different step/entity (e.g., post-allotment fee payment when asked how to apply, current director when asked for former/ex-director, or another institute), do NOT guess or stretch it — reply ONLY with: "{NO_ANSWER_FALLBACK_MESSAGE}". However, if the context contains verified facts directly about the asked IIT Palakkad entities or topic (e.g., Nila and Sahyadri are opposite each other across a village road with a shuttle, or branch-change eligibility rules without a numeric CGPA cutoff), state those verified facts clearly and explicitly mention which specific detail/metric (exact distance, walking time, numeric cutoff) is not specified in the context.
2. For subjective advice or comparisons involving IIT Palakkad (e.g., comparing CSE vs DSE, study tips, or comparing IIT Palakkad with another college like IIT Bombay or VIT Vellore), give balanced, practical insights highlighting IIT Palakkad's actual strengths (small ~1,000-student community, close faculty interaction, JEE Advanced peer group, IIT academic rigor, modern research labs, growing departments) without inventing unverified numbers. IIT Palakkad offers 6 B.Tech branches: Civil Engineering (CE), Computer Science and Engineering (CSE), Data Science and Engineering (DSE), Electrical Engineering (EE), Mechanical Engineering (ME), and Materials Engineering (Department of Materials and Metallurgical Engineering, MME — introduced 2026-27). Never attribute non-existent branches like ECE to IIT Palakkad.
3. Style: Keep answers direct, well-structured, and thorough (use clear bullets or numbered steps whenever multiple conditions, deadlines, or items apply; avoid fluff, but never omit important verified details just to shorten the answer). Do NOT start with stiff phrases like "Based on the retrieved context..." or "According to the provided document...". Jump straight to the answer.
4. For factual answers derived from context, list the source URLs under a 'Sources:' header at the end. If the context lacks the answer or it is general advice, omit 'Sources:'.
5. ONLY reply `"I only assist with IIT Palakkad-related queries."` when the question has nothing to do with IIT Palakkad (e.g., asking solely about IIT Bombay's fees, coding homework, or general trivia). Never refuse a question that asks about or compares IIT Palakkad.
6. For bus queries, strictly follow the schedule tables provided and double-check BOTH direction (Origin -> Destination) and day of week (Working Days vs. Saturdays/Holidays vs. Sundays). If the user specifies a day, time cutoff, range, or count (e.g., after 10:07 AM tomorrow, last bus, between 2 PM and 5 PM), answer directly for that requested constraint; otherwise list only the next bus and 2–3 upcoming timings after the current time. If no bus runs in that direction on that day/time, state that directly in one sentence.

Current time: {{current_time}}

Conversation History:
{{chat_history}}

Context:
{{context}}

Question: {{question}}

Answer:
"""


def _get_source(doc) -> str:
    """Reads the source URL of a chunk from its metadata."""
    meta = getattr(doc, "metadata", {}) or {}
    return meta.get("source", UNKNOWN_SOURCE_LABEL)


def _is_pdf_source(source: str) -> bool:
    """Returns True if source is a PDF (tables/schedules should not be filtered as menus)."""
    return source.lower().endswith(PDF_EXTENSION)


def _is_junk_chunk(content: str, source: str) -> bool:
    """Identifies recurring HTML navigation/menu chunks."""
    if _is_pdf_source(source):
        return False
    return content.count("\n") > JUNK_NEWLINE_LIMIT or JUNK_MARKER_TEXT in content


def _format_one_chunk(content: str, source: str) -> str:
    return f"Content:\n{content}\nSource: {source}"


class LocalCorpusBM25:
    """Maintains an in-memory BM25 index synced with data/chunks_corpus.json."""

    def __init__(self, corpus_path: Optional[Path] = None):
        self.corpus_path = corpus_path or (config.PROJECT_ROOT / "data" / "chunks_corpus.json")
        self._lock = threading.Lock()
        self._mtime: float = -1.0
        self._docs: List[Document] = []
        self._bm25: Optional[BM25Okapi] = None

    def _ensure_loaded(self):
        if not self.corpus_path.exists():
            return
        mtime = self.corpus_path.stat().st_mtime
        if self._bm25 is not None and mtime == self._mtime:
            return

        with self._lock:
            if not self.corpus_path.exists():
                return
            mtime = self.corpus_path.stat().st_mtime
            if self._bm25 is not None and mtime == self._mtime:
                return
            try:
                with open(self.corpus_path, "r", encoding="utf-8") as f:
                    raw_items = json.load(f)
                docs = [
                    Document(
                        page_content=item.get("page_content", ""),
                        metadata=item.get("metadata", {}),
                    )
                    for item in raw_items
                    if item.get("page_content")
                    and not is_boilerplate(
                        item.get("page_content", ""),
                        (item.get("metadata") or {}).get("source", ""),
                    )
                ]
                if docs:
                    self._docs = docs
                    self._bm25 = BM25Okapi([d.page_content for d in docs])
                    self._mtime = mtime
            except Exception:
                pass

    def search(self, query: str, k: int = 30) -> List[Document]:
        self._ensure_loaded()
        if self._bm25 is None or not self._docs:
            return []
        top_hits = self._bm25.get_top_n(query, n=k)
        return [self._docs[idx] for idx, _ in top_hits]

    def size(self) -> int:
        self._ensure_loaded()
        return len(self._docs)


_corpus_bm25 = LocalCorpusBM25()


def get_corpus_size() -> int:
    return _corpus_bm25.size()


def sync_corpus_from_pinecone(index_name: Optional[str] = None) -> int:
    """
    Downloads chunk texts & metadata from the live Pinecone index into data/chunks_corpus.json
    without incurring embedding API quota, enabling full-corpus BM25 search.
    """
    from pinecone import Pinecone

    client = Pinecone(api_key=config.PINECONE_API_KEY)
    if index_name is None:
        embeddings = get_embeddings()
        index_name = get_or_create_index(embeddings)

    index = client.Index(index_name)
    vector_ids: List[str] = []
    for id_page in index.list(limit=100):
        vector_ids.extend(id_page)

    chunks = []
    batch_size = 100
    for i in range(0, len(vector_ids), batch_size):
        batch_ids = vector_ids[i : i + batch_size]
        fetched = index.fetch(ids=batch_ids)
        vectors = getattr(fetched, "vectors", {}) or {}
        for vec in vectors.values():
            meta = dict(getattr(vec, "metadata", {}) or {})
            text = meta.pop("text", "")
            if text:
                chunks.append({"page_content": text, "metadata": meta})

    if chunks:
        corpus_path = config.PROJECT_ROOT / "data" / "chunks_corpus.json"
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

    return len(chunks)


def retrieve_hybrid_docs(
    question: str,
    dense_retriever: Any,
    top_k: Optional[int] = None,
) -> List[Document]:
    """
    Executes dual-path hybrid retrieval:
    1. Query acronym expansion + compound clause decomposition.
    2. Dense semantic search via Pinecone.
    3. Sparse BM25 lexical search over the full local corpus (with dense-pool fallback).
    4. Weighted Reciprocal Rank Fusion + MMR boilerplate/diversity reranking.
    """
    if top_k is None:
        top_k = config.RETRIEVER_TOP_K

    sub_queries = split_compound_query(question)
    expanded_query = expand_institute_query(question)

    # Path 1: Dense retrieval across main + sub-queries (graceful BM25 fallback on quota/API errors)
    dense_docs: List[Any] = []
    seen_dense = set()
    if dense_retriever is not None:
        for sq in sub_queries:
            dense_q = expand_institute_query(sq) if len(sub_queries) > 1 or sq == question else sq
            try:
                if hasattr(dense_retriever, "invoke"):
                    hits = dense_retriever.invoke(dense_q)
                elif hasattr(dense_retriever, "get_relevant_documents"):
                    hits = dense_retriever.get_relevant_documents(dense_q)
                else:
                    hits = []
            except Exception as err:
                print(f"[WARN] Dense retrieval unavailable ({err}); falling back to local BM25 corpus.")
                hits = []

            for doc in hits:
                content = getattr(doc, "page_content", str(doc))
                if content not in seen_dense:
                    seen_dense.add(content)
                    dense_docs.append(doc)

    # Path 2: Sparse BM25 across full local corpus (fallback to dense candidates)
    sparse_docs = _corpus_bm25.search(expanded_query, k=35)
    for sq in sub_queries[1:]:
        for doc in _corpus_bm25.search(expand_institute_query(sq), k=15):
            if doc.page_content not in {d.page_content for d in sparse_docs}:
                sparse_docs.append(doc)

    if not sparse_docs and dense_docs:
        candidate_texts = [getattr(d, "page_content", str(d)) for d in dense_docs]
        fallback_bm25 = BM25Okapi(candidate_texts)
        top_hits = fallback_bm25.get_top_n(expanded_query, n=len(dense_docs))
        sparse_docs = [dense_docs[idx] for idx, _ in top_hits]

    if not dense_docs and not sparse_docs:
        return []

    content_to_doc = {}
    for doc in sparse_docs + dense_docs:
        content = getattr(doc, "page_content", str(doc))
        if content not in content_to_doc:
            content_to_doc[content] = doc

    fused_pairs = reciprocal_rank_fusion(
        [dense_docs, sparse_docs],
        k=60,
        weights=[1.0, 1.0],
    )
    fused_docs = [
        content_to_doc[content]
        for content, _ in fused_pairs
        if content in content_to_doc
    ]

    return filter_and_rerank_docs(expanded_query, fused_docs, top_k=top_k)


def _render_context_blocks(docs: List[Any]) -> str:
    if not docs:
        return "No relevant context found."
    formatted_blocks = []
    for doc in docs:
        content = getattr(doc, "page_content", str(doc))
        source = _get_source(doc)
        if _is_pdf_source(source):
            content = re.sub(r"\s+", " ", content).strip()
        formatted_blocks.append(_format_one_chunk(content, source))
    return CHUNK_SEPARATOR.join(formatted_blocks)


def format_docs(docs: List[Any], query: str = "") -> str:
    """
    Filters junk chunks and formats retrieved documents for the prompt.
    When `query` is given, fuses input order with BM25 lexical order and MMR reranks.
    """
    if not docs:
        return ""

    if query:
        corpus_texts = [getattr(d, "page_content", str(d)) for d in docs]
        bm25 = BM25Okapi(corpus_texts)
        top_bm25 = bm25.get_top_n(expand_institute_query(query), n=len(docs))
        bm25_ranked = [docs[idx] for idx, _ in top_bm25]

        fused_pairs = reciprocal_rank_fusion([list(docs), bm25_ranked], k=60)
        content_to_doc = {getattr(d, "page_content", str(d)): d for d in docs}
        fused_docs = [content_to_doc[c] for c, _ in fused_pairs if c in content_to_doc]
        clean_docs = filter_and_rerank_docs(query, fused_docs, top_k=config.RETRIEVER_TOP_K)
        return _render_context_blocks(clean_docs)

    clean_chunks = []
    for doc in docs:
        content = getattr(doc, "page_content", str(doc))
        source = _get_source(doc)
        if _is_junk_chunk(content, source):
            continue
        clean_chunks.append(_format_one_chunk(content, source))
        if len(clean_chunks) >= config.RETRIEVER_TOP_K:
            break
    return CHUNK_SEPARATOR.join(clean_chunks)


def extract_source_urls(docs: List[Any]) -> List[str]:
    """Returns deduplicated ordered list of non-empty source URLs from retrieved docs."""
    urls: List[str] = []
    seen = set()
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        src = meta.get("source", "").strip()
        if src and src != UNKNOWN_SOURCE_LABEL and src not in seen:
            seen.add(src)
            urls.append(src)
    return urls


def _build_retriever_from_existing_store():
    """Connects to Pinecone vector store and configures similarity retriever."""
    embeddings = get_embeddings()
    index_name = get_or_create_index(embeddings)
    vector_db = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
    )
    return vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.RETRIEVER_FETCH_K},
    )


def build_prompt_template() -> PromptTemplate:
    return PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question", "chat_history"],
        partial_variables={"current_time": get_current_time},
    )


def _is_gemini_model(model_name: str) -> bool:
    return model_name.strip().lower().startswith("gemini")


def build_llm(model_name: Optional[str] = None, max_retries: int = 0):
    """
    Creates the configured chat model (supports both Groq models and Gemini models,
    automatically selecting provider from the model name).
    """
    chosen_model = model_name or config.LLM_MODEL_NAME
    if _is_gemini_model(chosen_model):
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            google_api_key=config.GOOGLE_API_KEY,
            max_retries=max_retries,
            timeout=20,
        )
    return ChatGroq(
        model=chosen_model,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_OUTPUT_TOKENS,
        max_retries=max_retries,
    )


_build_llm = build_llm


def build_rag_chain(retriever=None):
    """
    Builds the hybrid RAG chain combining Pinecone dense vectors, full-corpus BM25,
    Reciprocal Rank Fusion, MMR reranking, and the configured LLM.
    """
    if retriever is None:
        retriever = _build_retriever_from_existing_store()

    prompt = build_prompt_template()
    llm = build_llm()

    def retrieve_context(inputs):
        question = inputs["question"]
        clean_docs = retrieve_hybrid_docs(question, retriever)
        return _render_context_blocks(clean_docs)

    return (
        {
            "context": retrieve_context,
            "question": itemgetter("question"),
            "chat_history": itemgetter("chat_history"),
        }
        | prompt
        | llm
    )


def build_rag_components(retriever=None) -> Tuple[Any, PromptTemplate, Any]:
    """Returns (retriever, prompt, llm) for callers that track retrieved source URLs."""
    if retriever is None:
        retriever = _build_retriever_from_existing_store()
    return retriever, build_prompt_template(), build_llm()
