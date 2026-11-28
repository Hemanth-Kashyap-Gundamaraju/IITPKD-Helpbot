"""
Description: Unit tests for backend.query_service.QueryService, using tiny
    fake tools so no network or database is needed.
"""
from backend.query_service import QueryService, PLATFORM_CLI
from backend.utils.cache_utils import ResponseCache
from backend.utils.escalation import EscalationHandler
from backend.utils.response_utils import CUTOFF_FALLBACK_MESSAGE


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeChain:
    def __init__(self, content):
        self.content = content
        self.call_count = 0

    def invoke(self, chain_input):
        self.call_count += 1
        return FakeResponse(self.content)


class FakeLogger:
    def log_query(self, **kwargs):
        pass


def _make_service(chain):
    return QueryService(chain, ResponseCache(), FakeLogger(), EscalationHandler())


def test_escalation_skips_llm():
    chain = FakeChain("should not be used")
    result = _make_service(chain).answer_question("my fee is not reflecting", PLATFORM_CLI)
    assert result.escalated is True
    assert chain.call_count == 0


def test_second_identical_question_is_a_cache_hit():
    chain = FakeChain("The director is X.")
    service = _make_service(chain)
    service.answer_question("who is the director?", PLATFORM_CLI)
    second = service.answer_question("who is the director?", PLATFORM_CLI)
    assert second.cache_hit is True
    assert chain.call_count == 1


def test_cutoff_message_is_never_cached():
    chain = FakeChain("<think>cut off, never closed")
    service = _make_service(chain)
    first = service.answer_question("some question", PLATFORM_CLI)
    assert first.answer == CUTOFF_FALLBACK_MESSAGE
    service.answer_question("some question", PLATFORM_CLI)
    assert chain.call_count == 2   # asked the LLM again, so it was not cached