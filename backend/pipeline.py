import asyncio
import re
import time
from typing import Any, Callable, Dict, List, Optional

import config
from backend.chain_builder import (
    NO_ANSWER_FALLBACK_MESSAGE,
    _render_context_blocks,
    build_llm,
    build_prompt_template,
    build_rag_components,
    extract_source_urls,
    retrieve_hybrid_docs,
)
from backend.utils.analytics import QueryLogger, get_query_logger
from backend.utils.bm25 import STOPWORDS
from backend.utils.bus_schedule import BUS_SCHEDULE_PDF_URL, resolve_bus_query
from backend.utils.cache_utils import SemanticResponseCache, get_response_cache
from backend.utils.embeddings_utils import get_embeddings
from backend.utils.escalation import EscalationHandler, get_escalation_handler
from backend.utils.memory import SessionMemoryManager, build_llm_summarizer
from backend.utils.query_utils import contextualize_query, needs_contextual_rewrite
from backend.utils.reranker import LOW_DISCRIMINATION_TERMS, score_content_relevance
from backend.utils.response_utils import (
    CUTOFF_FALLBACK_MESSAGE,
    clean_llm_response,
    split_answer_and_sources,
)
from backend.utils.web_search import search_iitpkd_web

GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|hii+|good\s+(morning|afternoon|evening)|greetings|namaste)[!.\s]*$",
    re.IGNORECASE,
)
THANKS_PATTERN = re.compile(
    r"^(thanks|thank\s+you|thx|ok|okay|cool|got\s+it)[!.\s]*$",
    re.IGNORECASE,
)

GAP_PHRASES = (
    "don't have verified information",
    "do not have verified information",
    "does not provide",
    "does not include",
    "does not contain",
    "does not specify",
    "not mentioned in the provided context",
    "not available in the provided context",
    "no verified information",
)


class HelpbotPipeline:
    """
    Unified RAG pipeline shared across Web UI, FastAPI, WhatsApp, and CLI.
    Coordinates greeting fast-paths, escalation checks, conversational memory, query rewriting,
    two-tier semantic caching, dual-path hybrid retrieval, CRAG web fallback, LLM fallback, and analytics.
    """

    def __init__(
        self,
        retriever=None,
        llm=None,
        fallback_llm=None,
        cache: Optional[SemanticResponseCache] = None,
        logger: Optional[QueryLogger] = None,
        escalation: Optional[EscalationHandler] = None,
        memory: Optional[SessionMemoryManager] = None,
        web_search_fn: Optional[Callable[[str], List[Dict[str, str]]]] = None,
        enable_web_fallback: bool = True,
    ):
        if retriever is None or llm is None:
            built_ret, prompt, built_llm = build_rag_components(retriever=retriever)
            self.retriever = built_ret
            self.prompt = prompt
            self.llm = llm or built_llm
        else:
            self.retriever = retriever
            self.prompt = build_prompt_template()
            self.llm = llm

        if fallback_llm is not None:
            self.fallback_llm = fallback_llm
            self.utility_llm = fallback_llm
        else:
            try:
                self.fallback_llm = build_llm(config.LLM_FALLBACK_MODEL_NAME, max_retries=0)
            except Exception:
                self.fallback_llm = self.llm
            # High-RPM utility model for rewrites, summaries, and 3rd-tier burst overflow
            if config.GROQ_API_KEY and config.LLM_MODEL_NAME != "qwen/qwen3.8-27b":
                try:
                    self.utility_llm = build_llm("qwen/qwen3.8-27b", max_retries=0)
                except Exception:
                    self.utility_llm = self.fallback_llm
            else:
                self.utility_llm = self.fallback_llm

        if cache is not None:
            self.cache = cache
        else:
            embed_fn = None
            if config.GOOGLE_API_KEY:
                try:
                    embed_fn = get_embeddings().embed_query
                except Exception:
                    embed_fn = None
            self.cache = get_response_cache(embed_fn=embed_fn)
        self.logger = logger or get_query_logger()
        self.escalation = escalation or get_escalation_handler()
        self.memory = memory or SessionMemoryManager(
            max_recent_turns=config.CHAT_HISTORY_MAX_MESSAGES,
            summarizer_fn=build_llm_summarizer(self.utility_llm),
            ttl_seconds=config.CHAT_HISTORY_TTL_SECONDS,
            max_sessions=config.CHAT_HISTORY_MAX_SESSIONS,
            max_message_chars=config.CHAT_HISTORY_MESSAGE_MAX_CHARS,
        )
        self.enable_web_fallback = enable_web_fallback
        self.web_search_fn = web_search_fn or search_iitpkd_web

    @staticmethod
    def _check_chitchat(question: str) -> Optional[str]:
        if GREETING_PATTERN.match(question):
            return (
                "Hello! I am the IIT Palakkad Student Assistant. "
                "Ask me about campus bus schedules, faculty directory, placements, admissions, or hostel contacts."
            )
        if THANKS_PATTERN.match(question):
            return "You're welcome! Let me know if you need anything else about IIT Palakkad."
        return None

    @staticmethod
    def _is_time_sensitive(question: str) -> bool:
        """Real-time transit queries depend on current clock and must not serve stale cached times."""
        q = question.lower()
        has_transit = any(w in q for w in ("bus", "buses", "shuttle"))
        has_clock = bool(re.search(r"\b(next|now|today|upcoming|evening|morning|tonight)\b", q))
        return has_transit and has_clock

    @staticmethod
    def _is_cacheable_answer(answer: str) -> bool:
        """Prevents truncated cutoff responses from poisoning the cache."""
        return bool(answer) and answer != CUTOFF_FALLBACK_MESSAGE

    @staticmethod
    def _is_out_of_domain(clean_body: str) -> bool:
        lower = clean_body.lower()
        return (
            "only assist with iit palakkad" in lower
            or "only assist with institute-related" in lower
            or "unrelated to academics" in lower
        )

    @staticmethod
    def _has_knowledge_gap(clean_body: str) -> bool:
        if NO_ANSWER_FALLBACK_MESSAGE in clean_body:
            return True
        lower = clean_body.lower()
        return any(phrase in lower for phrase in GAP_PHRASES)

    @staticmethod
    def _finalize_answer_and_sources(
        raw_answer: str,
        retrieved_sources: List[str],
    ):
        clean_body, cited_urls = split_answer_and_sources(raw_answer)
        if HelpbotPipeline._is_out_of_domain(clean_body):
            return clean_body, []
        if HelpbotPipeline._has_knowledge_gap(clean_body):
            return clean_body, cited_urls
        final_sources = cited_urls if cited_urls else retrieved_sources
        return clean_body, final_sources

    @staticmethod
    def _has_weak_retrieval(question: str, docs: List[Any], min_coverage: float = 0.45) -> bool:
        """Detects when retrieved chunks fail to cover discriminative terms in the user's question."""
        tokens = [
            t for t in re.findall(r"\w+", question.lower())
            if len(t) > 2 and t not in STOPWORDS and t not in LOW_DISCRIMINATION_TERMS
        ]
        # Avoid triggering extra web fetches on very short/single-term prompts
        if len(tokens) < 2:
            return False
        if not docs:
            return True
        best = max(
            score_content_relevance(
                question,
                getattr(d, "page_content", str(d)),
                source=(getattr(d, "metadata", {}) or {}).get("source", ""),
                title=(getattr(d, "metadata", {}) or {}).get("title", ""),
            )
            for d in docs
        )
        return best < min_coverage

    @staticmethod
    def _should_trigger_crag(
        clean_body: str,
        question: str,
        docs: Optional[List[Any]] = None,
    ) -> bool:
        if HelpbotPipeline._is_out_of_domain(clean_body):
            return False
        if HelpbotPipeline._has_knowledge_gap(clean_body):
            return len(question.strip()) >= 4
        return docs is not None and HelpbotPipeline._has_weak_retrieval(question, docs)

    @staticmethod
    def _format_web_context(web_hits: List[Dict[str, str]], max_total_chars: int = 4500) -> str:
        blocks = []
        used = 0
        for idx, h in enumerate(web_hits):
            body_text = (h.get("excerpt") or h.get("snippet", ""))[:1400]
            block = (
                f"Title: {h.get('title', '')}\n"
                f"Snippet: {h.get('snippet', '')}\n"
                f"Content: {body_text}\n"
                f"Source: {h.get('url', '')}"
            )
            if idx >= 2 and used + len(block) > max_total_chars:
                # Keep compact snippet-only entry for remaining URLs without blowing token budget
                block = (
                    f"Title: {h.get('title', '')}\n"
                    f"Snippet: {h.get('snippet', '')}\n"
                    f"Source: {h.get('url', '')}"
                )
            blocks.append(block)
            used += len(block)
        return "\n\n---\n\n".join(blocks)

    def _run_crag_sync(self, standalone_q: str, chat_history: str, internal_context: str = ""):
        web_hits = self.web_search_fn(standalone_q)
        if not web_hits:
            return None, []
        web_context = self._format_web_context(web_hits)
        trimmed_internal = internal_context[:900] if internal_context else ""
        combined_context = (
            "NOTE: External web search results (including Wikipedia, NIRF, news, and educational portals) "
            "are included below alongside institute pages. Answer directly using verified facts from these "
            "web results and list the source URLs under 'Sources:'.\n\n"
            + (
                f"{trimmed_internal}\n\n--- External Web Search Results ---\n\n{web_context}"
                if trimmed_internal
                else web_context
            )
        )
        formatted = self.prompt.format(
            context=combined_context,
            question=standalone_q,
            chat_history=chat_history or "None",
        )
        raw = self._invoke_with_fallback(formatted)
        body, cited = split_answer_and_sources(raw)
        if NO_ANSWER_FALLBACK_MESSAGE in body and not cited:
            return None, []
        urls = cited if cited else [h["url"] for h in web_hits if h.get("url")]
        return body, urls

    async def _run_crag_async(self, standalone_q: str, chat_history: str, internal_context: str = ""):
        web_hits = await asyncio.to_thread(self.web_search_fn, standalone_q)
        if not web_hits:
            return None, []
        web_context = self._format_web_context(web_hits)
        trimmed_internal = internal_context[:900] if internal_context else ""
        combined_context = (
            "NOTE: External web search results (including Wikipedia, NIRF, news, and educational portals) "
            "are included below alongside institute pages. Answer directly using verified facts from these "
            "web results and list the source URLs under 'Sources:'.\n\n"
            + (
                f"{trimmed_internal}\n\n--- External Web Search Results ---\n\n{web_context}"
                if trimmed_internal
                else web_context
            )
        )
        formatted = self.prompt.format(
            context=combined_context,
            question=standalone_q,
            chat_history=chat_history or "None",
        )
        raw = await self._ainvoke_with_fallback(formatted)
        body, cited = split_answer_and_sources(raw)
        if NO_ANSWER_FALLBACK_MESSAGE in body and not cited:
            return None, []
        urls = cited if cited else [h["url"] for h in web_hits if h.get("url")]
        return body, urls

    def _record_and_format(
        self,
        question: str,
        answer: str,
        sources: List[str],
        session_id: str,
        platform: str,
        start_time: float,
        cached: bool,
        cache_type: Optional[str],
        escalated: bool,
        standalone_query: str,
        crag_fallback: bool = False,
    ) -> Dict[str, Any]:
        if self._is_cacheable_answer(answer):
            self.memory.add_turn(session_id, question, answer)
        latency_ms = round((time.time() - start_time) * 1000, 2)
        try:
            qid = self.logger.log_query(
                question=question,
                answer=answer,
                source_urls=sources,
                response_time_ms=latency_ms,
                cache_hit=cached,
                platform=platform,
            )
        except Exception as err:
            print(f"[WARN] Analytics logging failed: {err}")
            qid = None

        return {
            "query_id": qid,
            "answer": answer,
            "sources": sources,
            "cached": cached,
            "cache_type": cache_type,
            "escalated": escalated,
            "crag_fallback": crag_fallback,
            "standalone_query": standalone_query,
            "latency_ms": latency_ms,
        }

    @staticmethod
    def _extract_retry_delay(err: Exception) -> Optional[float]:
        msg = str(err).lower()
        if "429" not in msg and "rate limit" not in msg and "rate_limit" not in msg:
            return None
        # Never stall on daily/project quota caps where sleeping seconds cannot help
        if "perday" in msg or "free_tier_requests" in msg or re.search(r"retry in\s+\d+h", msg):
            return None
        match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", msg)
        if match:
            return min(float(match.group(1)) + 0.4, 12.0)
        return 3.5

    def _invoke_with_fallback(self, formatted_prompt: str) -> str:
        try:
            return clean_llm_response(self.llm.invoke(formatted_prompt))
        except Exception:
            for attempt in range(3):
                try:
                    return clean_llm_response(self.fallback_llm.invoke(formatted_prompt))
                except Exception as exc:
                    if attempt == 0 and getattr(self, "utility_llm", None) not in (None, self.fallback_llm, self.llm):
                        try:
                            return clean_llm_response(self.utility_llm.invoke(formatted_prompt))
                        except Exception:
                            pass
                    delay = self._extract_retry_delay(exc)
                    if delay is not None and attempt < 2:
                        time.sleep(delay)
                        continue
                    raise

    async def _ainvoke_with_fallback(self, formatted_prompt: str) -> str:
        try:
            return clean_llm_response(await self.llm.ainvoke(formatted_prompt))
        except Exception:
            for attempt in range(3):
                try:
                    return clean_llm_response(await self.fallback_llm.ainvoke(formatted_prompt))
                except Exception as exc:
                    if attempt == 0 and getattr(self, "utility_llm", None) not in (None, self.fallback_llm, self.llm):
                        try:
                            return clean_llm_response(await self.utility_llm.ainvoke(formatted_prompt))
                        except Exception:
                            pass
                    delay = self._extract_retry_delay(exc)
                    if delay is not None and attempt < 2:
                        await asyncio.sleep(delay)
                        continue
                    raise

    def run(
        self,
        question: str,
        session_id: str = "default",
        platform: str = "unknown",
        force_web: bool = False,
    ) -> Dict[str, Any]:
        start_time = time.time()
        clean_q = question.strip()

        chitchat_reply = self._check_chitchat(clean_q)
        if chitchat_reply:
            return self._record_and_format(
                clean_q, chitchat_reply, [], session_id, platform,
                start_time, False, None, False, clean_q,
            )

        escalation_msg = self.escalation.check_escalation(clean_q)
        if escalation_msg:
            return self._record_and_format(
                clean_q, escalation_msg, [], session_id, platform,
                start_time, False, None, True, clean_q,
            )

        chat_history = self.memory.get_history(session_id)
        standalone_q = contextualize_query(clean_q, chat_history, llm=self.utility_llm)
        unresolved_followup = (
            needs_contextual_rewrite(clean_q, chat_history) and standalone_q == clean_q
        )

        bus_answer = resolve_bus_query(standalone_q)
        if bus_answer:
            return self._record_and_format(
                clean_q, bus_answer, [BUS_SCHEDULE_PDF_URL], session_id, platform,
                start_time, False, None, False, standalone_q,
            )

        time_sensitive = self._is_time_sensitive(standalone_q)
        allow_cache = not force_web and not time_sensitive and not unresolved_followup

        if allow_cache:
            cached = self.cache.get_with_meta(standalone_q)
            if cached is not None:
                answer, sources, hit_type = cached
                return self._record_and_format(
                    clean_q, answer, sources, session_id, platform,
                    start_time, True, hit_type, False, standalone_q,
                )

        docs = retrieve_hybrid_docs(standalone_q, self.retriever)
        retrieved_sources = extract_source_urls(docs)
        context_str = _render_context_blocks(docs)

        if force_web and self.enable_web_fallback:
            crag_body, crag_urls = self._run_crag_sync(standalone_q, chat_history, context_str)
            if crag_body:
                if allow_cache and self._is_cacheable_answer(crag_body):
                    self.cache.put(standalone_q, crag_body, source_urls=crag_urls)
                return self._record_and_format(
                    clean_q, crag_body, crag_urls, session_id, platform,
                    start_time, False, None, False, standalone_q, crag_fallback=True,
                )

        formatted_prompt = self.prompt.format(
            context=context_str,
            question=standalone_q,
            chat_history=chat_history or "None",
        )
        raw_answer = self._invoke_with_fallback(formatted_prompt)
        answer, sources = self._finalize_answer_and_sources(raw_answer, retrieved_sources)

        crag_used = False
        if self.enable_web_fallback and self._should_trigger_crag(answer, standalone_q, docs):
            crag_body, crag_urls = self._run_crag_sync(standalone_q, chat_history, context_str)
            if crag_body:
                answer, sources = crag_body, crag_urls
                crag_used = True

        if allow_cache and self._is_cacheable_answer(answer):
            self.cache.put(standalone_q, answer, source_urls=sources)

        return self._record_and_format(
            clean_q, answer, sources, session_id, platform,
            start_time, False, None, False, standalone_q, crag_fallback=crag_used,
        )

    async def arun(
        self,
        question: str,
        session_id: str = "default",
        platform: str = "unknown",
        force_web: bool = False,
    ) -> Dict[str, Any]:
        start_time = time.time()
        clean_q = question.strip()

        chitchat_reply = self._check_chitchat(clean_q)
        if chitchat_reply:
            return self._record_and_format(
                clean_q, chitchat_reply, [], session_id, platform,
                start_time, False, None, False, clean_q,
            )

        escalation_msg = self.escalation.check_escalation(clean_q)
        if escalation_msg:
            return self._record_and_format(
                clean_q, escalation_msg, [], session_id, platform,
                start_time, False, None, True, clean_q,
            )

        chat_history = self.memory.get_history(session_id)
        standalone_q = await asyncio.to_thread(
            contextualize_query, clean_q, chat_history, self.utility_llm
        )
        unresolved_followup = (
            needs_contextual_rewrite(clean_q, chat_history) and standalone_q == clean_q
        )

        bus_answer = resolve_bus_query(standalone_q)
        if bus_answer:
            return self._record_and_format(
                clean_q, bus_answer, [BUS_SCHEDULE_PDF_URL], session_id, platform,
                start_time, False, None, False, standalone_q,
            )

        time_sensitive = self._is_time_sensitive(standalone_q)
        allow_cache = not force_web and not time_sensitive and not unresolved_followup

        if allow_cache:
            cached = await asyncio.to_thread(self.cache.get_with_meta, standalone_q)
            if cached is not None:
                answer, sources, hit_type = cached
                return self._record_and_format(
                    clean_q, answer, sources, session_id, platform,
                    start_time, True, hit_type, False, standalone_q,
                )

        docs = await asyncio.to_thread(retrieve_hybrid_docs, standalone_q, self.retriever)
        retrieved_sources = extract_source_urls(docs)
        context_str = _render_context_blocks(docs)

        if force_web and self.enable_web_fallback:
            crag_body, crag_urls = await self._run_crag_async(standalone_q, chat_history, context_str)
            if crag_body:
                if allow_cache and self._is_cacheable_answer(crag_body):
                    await asyncio.to_thread(self.cache.put, standalone_q, crag_body, None, crag_urls)
                return self._record_and_format(
                    clean_q, crag_body, crag_urls, session_id, platform,
                    start_time, False, None, False, standalone_q, crag_fallback=True,
                )

        formatted_prompt = self.prompt.format(
            context=context_str,
            question=standalone_q,
            chat_history=chat_history or "None",
        )
        raw_answer = await self._ainvoke_with_fallback(formatted_prompt)
        answer, sources = self._finalize_answer_and_sources(raw_answer, retrieved_sources)

        crag_used = False
        if self.enable_web_fallback and self._should_trigger_crag(answer, standalone_q, docs):
            crag_body, crag_urls = await self._run_crag_async(standalone_q, chat_history, context_str)
            if crag_body:
                answer, sources = crag_body, crag_urls
                crag_used = True

        if allow_cache and self._is_cacheable_answer(answer):
            await asyncio.to_thread(self.cache.put, standalone_q, answer, None, sources)

        return self._record_and_format(
            clean_q, answer, sources, session_id, platform,
            start_time, False, None, False, standalone_q, crag_fallback=crag_used,
        )
