import uuid
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# Load env variables so API keys are present (must happen before importing config)
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from backend.chain_builder import build_rag_chain
from backend.service_factory import build_query_service
from backend.query_service import PLATFORM_STREAMLIT

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
PAGE_TITLE = "IITPKD Helpbot"
PAGE_ICON = "🎓"
PAGE_LAYOUT = "centered"
HEADING_TEXT = "IIT Palakkad Helper Bot 🎓"
INTRO_TEXT = "Ask me anything about IIT Palakkad! I am powered by RAG and Pinecone vectors."
CHAT_INPUT_HINT = "E.g., Who is the director?"
SPINNER_TEXT = "Searching the knowledge base..."

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"

ESCALATED_TEMPLATE = "🚨 **Escalated Issue:**\n\n{answer}"
CACHED_TEMPLATE = "⚡ **(Cached Response)**\n\n{answer}"
ERROR_TEMPLATE = "Sorry, an error occurred while generating the answer: {error}"
CONNECTION_ERROR_TEMPLATE = "Failed to connect to database: {error}"

# Names of the values we keep in Streamlit's per-tab memory.
MESSAGES_KEY = "messages"
SESSION_ID_KEY = "session_id"


def _setup_page():
    """
    Description: Sets the browser tab title and shows the page heading and intro.
    Inputs: none. Reads globals PAGE_TITLE, PAGE_ICON, PAGE_LAYOUT,
        HEADING_TEXT, INTRO_TEXT.
    Outputs: no return value. Draws on the page.
    Dependencies: uses streamlit.
    Utilities: called by main().
    """
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout=PAGE_LAYOUT)
    st.title(HEADING_TEXT)
    st.markdown(INTRO_TEXT)


@st.cache_resource
def get_query_service():
    """
    Description: Builds the RAG chain and the QueryService once, and keeps
        them for every later page refresh (Streamlit re-runs this whole
        file on every click, so we must not rebuild them each time).
    Inputs: none.
    Outputs: returns a QueryService.
    Dependencies: calls build_rag_chain(), build_query_service().
    Utilities: called by main().
    """
    rag_chain = build_rag_chain(retriever=None)
    return build_query_service(rag_chain)


def _get_session_id():
    """
    Description: Returns this browser tab's conversation id. Makes a new
        random one the first time. One tab = one conversation, so chat
        memory never mixes two visitors.
    Inputs: none. Reads/sets st.session_state[SESSION_ID_KEY].
    Outputs: returns a string.
    Dependencies: uses uuid.uuid4().
    Utilities: called by _run_query().
    """
    if SESSION_ID_KEY not in st.session_state:
        st.session_state[SESSION_ID_KEY] = str(uuid.uuid4())
    return st.session_state[SESSION_ID_KEY]


def _init_chat_messages():
    """
    Description: Makes an empty list of on-screen messages if this tab has none yet.
    Inputs: none. Reads/sets st.session_state[MESSAGES_KEY].
    Outputs: no return value.
    Dependencies: none.
    Utilities: called by main().
    """
    if MESSAGES_KEY not in st.session_state:
        st.session_state[MESSAGES_KEY] = []


def _add_message(role, content):
    """
    Description: Saves one message so it is shown again on the next re-run.
        This list is only for the screen - the bot's own memory lives in
        the QueryService.
    Inputs: role (ROLE_USER or ROLE_ASSISTANT), content (string).
    Outputs: no return value. Changes st.session_state[MESSAGES_KEY].
    Dependencies: none.
    Utilities: called by _handle_prompt().
    """
    st.session_state[MESSAGES_KEY].append({"role": role, "content": content})


def _show_chat_history():
    """
    Description: Draws all earlier messages of this tab on the page.
    Inputs: none. Reads st.session_state[MESSAGES_KEY].
    Outputs: no return value. Draws on the page.
    Dependencies: uses streamlit.
    Utilities: called by main().
    """
    for message in st.session_state[MESSAGES_KEY]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def _format_for_display(result):
    """
    Description: Adds the right label to an answer - escalated, cached, or
        none. Pure logic, easy to test with a fake result.
    Inputs: result (QueryResult). Reads globals ESCALATED_TEMPLATE, CACHED_TEMPLATE.
    Outputs: returns a string.
    Dependencies: none.
    Utilities: called by _run_query().
    """
    if result.escalated:
        return ESCALATED_TEMPLATE.format(answer=result.answer)
    if result.cache_hit:
        return CACHED_TEMPLATE.format(answer=result.answer)
    return result.answer


def _run_query(query_service, prompt):
    """
    Description: Sends one question to the QueryService. If anything goes
        wrong, returns a friendly error message instead of crashing the page.
    Inputs: query_service (QueryService), prompt (string). Reads global
        PLATFORM_STREAMLIT, ERROR_TEMPLATE.
    Outputs: returns (plain_answer, display_text) - both strings.
    Dependencies: calls _get_session_id(), _format_for_display().
    Utilities: called by _answer_prompt().
    """
    try:
        result = query_service.answer_question(prompt, PLATFORM_STREAMLIT, _get_session_id())
        return result.answer, _format_for_display(result)
    except Exception as error:
        error_message = ERROR_TEMPLATE.format(error=error)
        return error_message, error_message


def _answer_prompt(query_service, prompt):
    """
    Description: Shows the assistant's bubble with a spinner, runs the
        question, and shows the answer in it.
    Inputs: query_service (QueryService), prompt (string). Reads global SPINNER_TEXT.
    Outputs: returns the plain answer (string) so it can be saved.
    Dependencies: calls _run_query(); uses streamlit.
    Utilities: called by _handle_prompt().
    """
    with st.chat_message(ROLE_ASSISTANT):
        message_placeholder = st.empty()
        with st.spinner(SPINNER_TEXT):
            plain_answer, display_text = _run_query(query_service, prompt)
        message_placeholder.markdown(display_text)
    return plain_answer


def _handle_prompt(query_service, prompt):
    """
    Description: Handles one new question end to end: shows it, answers it,
        and saves both for the screen.
    Inputs: query_service (QueryService), prompt (string).
    Outputs: no return value.
    Dependencies: calls _add_message(), _answer_prompt(); uses streamlit.
    Utilities: called by main().
    """
    _add_message(ROLE_USER, prompt)
    with st.chat_message(ROLE_USER):
        st.markdown(prompt)

    plain_answer = _answer_prompt(query_service, prompt)
    _add_message(ROLE_ASSISTANT, plain_answer)


def main():
    """
    Description: The page itself - sets up the page, connects the service,
        shows old messages, and handles a new question if there is one.
    Inputs: none.
    Outputs: no return value.
    Dependencies: calls _setup_page(), get_query_service(),
        _init_chat_messages(), _show_chat_history(), _handle_prompt().
    Utilities: called at the bottom of this file.
    """
    _setup_page()

    try:
        query_service = get_query_service()
    except Exception as error:
        st.error(CONNECTION_ERROR_TEMPLATE.format(error=error))
        st.stop()

    _init_chat_messages()
    _show_chat_history()

    prompt = st.chat_input(CHAT_INPUT_HINT)
    if prompt:
        _handle_prompt(query_service, prompt)


main()