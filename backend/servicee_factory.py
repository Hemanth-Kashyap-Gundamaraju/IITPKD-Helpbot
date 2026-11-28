from backend.query_service import QueryService
from backend.utils.cache_utils import get_response_cache
from backend.utils.analytics import get_query_logger
from backend.utils.escalation import get_escalation_handler


def build_query_service(rag_chain):
    """
    Description: Builds a QueryService using the shared cache, logger and
        escalation handler of the app.
    Inputs: rag_chain (the LangChain runnable).
    Outputs: returns a QueryService.
    Dependencies: calls get_response_cache(), get_query_logger(),
        get_escalation_handler().
    Utilities: called by asgi.py, interface/cli.py, app.py.
    """
    return QueryService(
        rag_chain, get_response_cache(), get_query_logger(), get_escalation_handler()
    )