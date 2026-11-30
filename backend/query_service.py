import time
from backend.utils.memory_utils import get_chat_memory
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


def _is_real_answer(answer):
    """
    Description: Checks that an answer is a real one - the "response was
        cut off" message is not. Real answers may be cached and remembered.
    Inputs: answer (string). Reads global CUTOFF_FALLBACK_MESSAGE.
    Outputs: returns True/False.
    Utilities: called by QueryService._finish_llm_answer() and _remember().
    """
    return answer != CUTOFF_FALLBACK_MESSAGE


def _has_history(history_text):
    """
    Description: Checks if the conversation already has earlier messages.
    Inputs: history_text (string). Reads global EMPTY_CHAT_HISTORY.
    Outputs: returns True/False.
    Utilities: called by QueryService._check_shortcuts() and _finish_llm_answer().
    """
    return history_text != EMPTY_CHAT_HISTORY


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
        cache check, LLM call, cache save, memory save and logging.
        WhatsApp, the chat API, the CLI and Streamlit all call this.
    Inputs (constructor): rag_chain, response_cache, query_logger,
        escalation_handler, chat_memory (all passed in from outside, so
        tests can pass fake ones).
    Utilities: used by asgi.py, interface/cli.py, app.py.
    """

    def __init__(
        self,
        rag_chain,
        response_cache,
        query_logger,
        escalation_handler,
        chat_memory=None,
    ):
        self.rag_chain = rag_chain
        self.response_cache = response_cache
        self.query_logger = query_logger
        self.escalation_handler = escalation_handler
        self.chat_memory = chat_memory or get_chat_memory()

    def _get_history_text(self, session_id):
        """
        Description: Reads the remembered conversation for a session.
            No session id means "no memory" (an empty history).
        Inputs: session_id (string or None). Reads global EMPTY_CHAT_HISTORY.
        Outputs: returns a string.
        Utilities: called by answer_question() and answer_question_async().
        """
        if session_id is None:
            return EMPTY_CHAT_HISTORY
        return self.chat_memory.get_history_text(session_id)

    def _check_shortcuts(self, question, history_text):
        """
        Description: Tries the cheap ways to answer without the LLM.
            Escalation always works. The cache is used only for the FIRST
            message of a conversation, because a follow-up like "and the
            fees?" depends on the earlier messages.
        Inputs: question (string), history_text (string).
        Outputs: returns a QueryResult, or None if the LLM is needed.
        Dependencies: calls _has_history().
        Utilities: called by answer_question() and answer_question_async().
        """
        escalation_answer = self.escalation_handler.check_escalation(question)
        if escalation_answer:
            return QueryResult(escalation_answer, escalated=True)

        if _has_history(history_text):
            return None

        cached_answer = self.response_cache.get(question)
        if cached_answer is not None:
            return QueryResult(cached_answer, cache_hit=True)

        return None

    def _finish_llm_answer(self, question, response, history_text):
        """
        Description: Cleans the raw LLM response and caches it if it is
            safe (a real answer to a first message).
        Inputs: question (string), response (raw LangChain response),
            history_text (string).
        Outputs: returns a QueryResult.
        Dependencies: calls _is_real_answer(), _has_history().
        Utilities: called by answer_question() and answer_question_async().
        """
        answer = clean_llm_response(response)
        if _is_real_answer(answer) and not _has_history(history_text):
            self.response_cache.put(question, answer)
        return QueryResult(answer)

    def _remember(self, session_id, question, result):
        """
        Description: Saves the question and answer in chat memory, so the
            next message can use them. Skips when there is no session id or
            the answer was the "cut off" message.
        Inputs: session_id (string or None), question (string), result (QueryResult).
        Outputs: no return value.
        Dependencies: calls _is_real_answer().
        Utilities: called by answer_question() and answer_question_async().
        """
        if session_id is None or not _is_real_answer(result.answer):
            return
        self.chat_memory.add_exchange(session_id, question, result.answer)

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

    def answer_question(self, question, platform, session_id=None):
        """
        Description: Sync version (for CLI and Streamlit).
        Inputs: question (string), platform (string), session_id (string or
            None - who is talking; None means no memory).
        Outputs: returns a QueryResult.
        Utilities: called by cli.py and app.py.
        """
        start_time = time.time()
        history_text = self._get_history_text(session_id)
        result = self._check_shortcuts(question, history_text)
        if result is None:
            response = self.rag_chain.invoke(_build_chain_input(question, history_text))
            result = self._finish_llm_answer(question, response, history_text)
        self._remember(session_id, question, result)
        self._log_result(question, result, start_time, platform)
        return result

    async def answer_question_async(self, question, platform, session_id=None):
        """
        Description: Async version (for FastAPI), same steps as above.
        Inputs: question (string), platform (string), session_id (string or None).
        Outputs: returns a QueryResult.
        Utilities: called by asgi.py.
        """
        start_time = time.time()
        history_text = self._get_history_text(session_id)
        result = self._check_shortcuts(question, history_text)
        if result is None:
            response = await self.rag_chain.ainvoke(_build_chain_input(question, history_text))
            result = self._finish_llm_answer(question, response, history_text)
        self._remember(session_id, question, result)
        self._log_result(question, result, start_time, platform)
        return result