import time
from backend.utils.response_utils import clean_llm_response, CUTOFF_FALLBACK_MESSAGE

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
PLATFORM_WHATSAPP = "whatsapp"
PLATFORM_CHAT_API = "chat_api"
PLATFORM_CLI = "cli"
PLATFORM_STREAMLIT = "streamlit_web"

EMPTY_CHAT_HISTORY = ""
MILLISECONDS_PER_SECOND = 1000


class QueryResult:
    """
    Description: Holds the outcome of one question - the answer text and
        how it was produced (escalation, cache, or LLM).
    Inputs (constructor): answer (string), cache_hit (bool), escalated (bool).
    Utilities: returned by QueryService methods.
    """

    def __init__(self, answer, cache_hit=False, escalated=False):
        self.answer = answer
        self.cache_hit = cache_hit
        self.escalated = escalated


def _should_cache(answer):
    """
    Description: Decides if an answer is safe to save in the cache.
        The "response was cut off" message must never be cached.
    Inputs: answer (string). Reads global CUTOFF_FALLBACK_MESSAGE.
    Outputs: returns True/False.
    Utilities: called by QueryService._finish_llm_answer().
    """
    return answer != CUTOFF_FALLBACK_MESSAGE


def _build_chain_input(question, chat_history):
    """
    Description: Builds the dictionary the RAG chain expects.
    Inputs: question (string), chat_history (string).
    Outputs: returns a dict.
    Utilities: called by answer_question() and answer_question_async().
    """
    return {"question": question, "chat_history": chat_history}


def _milliseconds_since(start_time):
    """
    Description: Turns a start time into elapsed milliseconds.
    Inputs: start_time (float from time.time()). Reads MILLISECONDS_PER_SECOND.
    Outputs: returns a float.
    Utilities: called by QueryService._log_result().
    """
    return (time.time() - start_time) * MILLISECONDS_PER_SECOND


class QueryService:
    """
    Description: The ONE place that answers a question: escalation check,
        cache check, LLM call, cache save, and logging. WhatsApp, the chat
        API, the CLI and Streamlit all call this instead of repeating it.
    Inputs (constructor): rag_chain, response_cache, query_logger,
        escalation_handler (all passed in from outside, so tests can pass
        fake ones).
    Utilities: used by asgi.py, interface/cli.py, app.py.
    """

    def __init__(self, rag_chain, response_cache, query_logger, escalation_handler):
        self.rag_chain = rag_chain
        self.response_cache = response_cache
        self.query_logger = query_logger
        self.escalation_handler = escalation_handler

    def _check_shortcuts(self, question):
        """
        Description: Tries the two cheap ways to answer - escalation first,
            then the cache. Neither one calls the LLM.
        Inputs: question (string).
        Outputs: returns a QueryResult, or None if the LLM is needed.
        Utilities: called by answer_question() and answer_question_async().
        """
        escalation_answer = self.escalation_handler.check_escalation(question)
        if escalation_answer:
            return QueryResult(escalation_answer, escalated=True)

        cached_answer = self.response_cache.get(question)
        if cached_answer is not None:
            return QueryResult(cached_answer, cache_hit=True)

        return None

    def _finish_llm_answer(self, question, response):
        """
        Description: Cleans the raw LLM response and caches it if it is safe.
        Inputs: question (string), response (raw LangChain response).
        Outputs: returns a QueryResult.
        Utilities: called by answer_question() and answer_question_async().
        """
        answer = clean_llm_response(response)
        if _should_cache(answer):
            self.response_cache.put(question, answer)
        return QueryResult(answer)

    def _log_result(self, question, result, start_time, platform):
        """
        Description: Saves the interaction to analytics. A logging error
            must never stop the user from getting their answer.
        Inputs: question (string), result (QueryResult), start_time (float),
            platform (string).
        Outputs: no return value.
        Utilities: called by answer_question() and answer_question_async().
        """
        try:
            self.query_logger.log_query(
                question=question,
                answer=result.answer,
                source_urls=[],
                response_time_ms=_milliseconds_since(start_time),
                cache_hit=result.cache_hit,
                platform=platform,
            )
        except Exception as error:
            print(f"Warning: could not log query - {error}")

    def answer_question(self, question, platform, chat_history=EMPTY_CHAT_HISTORY):
        """
        Description: Sync version (for CLI and Streamlit).
        Inputs: question (string), platform (string), chat_history (string).
        Outputs: returns a QueryResult.
        Utilities: called by cli.py and app.py.
        """
        start_time = time.time()
        result = self._check_shortcuts(question)
        if result is None:
            response = self.rag_chain.invoke(_build_chain_input(question, chat_history))
            result = self._finish_llm_answer(question, response)
        self._log_result(question, result, start_time, platform)
        return result

    async def answer_question_async(self, question, platform, chat_history=EMPTY_CHAT_HISTORY):
        """
        Description: Async version (for FastAPI), same steps as above.
        Inputs: question (string), platform (string), chat_history (string).
        Outputs: returns a QueryResult.
        Utilities: called by asgi.py.
        """
        start_time = time.time()
        result = self._check_shortcuts(question)
        if result is None:
            response = await self.rag_chain.ainvoke(_build_chain_input(question, chat_history))
            result = self._finish_llm_answer(question, response)
        self._log_result(question, result, start_time, platform)
        return result