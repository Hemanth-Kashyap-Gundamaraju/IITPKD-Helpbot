import sys
import time
import threading
from backend.query_service import PLATFORM_CLI

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
CLI_SESSION_ID = "cli-session"   # one terminal window = one conversation

EXIT_WORDS = ("exit", "quit")
WELCOME_MESSAGE = "\n--- IIT Palakkad Helpbot (terminal) ---"
EXIT_HINT_MESSAGE = "Type 'exit' or 'quit' to stop."
GOODBYE_MESSAGE = "Shutting down chatbot. Goodbye!"
PROMPT_TEXT = "\nYour Question: "
ANSWER_TEMPLATE = "Answer: {answer}"
ERROR_TEMPLATE = "\nAn execution error occurred: {error}"

TICK_TEMPLATE = "\rThinking... [{seconds}s]"
TICK_INTERVAL_SECONDS = 1
CLEAR_LINE_WIDTH = 30


class LoadingIndicator:
    """
    Description: Shows a live ticking "Thinking... [Ns]" counter on the
        terminal while a slow network call runs in the background. Groups
        together the thread and its stop-signal as attributes on one object.
    Inputs (constructor): none.
    Utilities: used by execute_query_with_loading().
    """

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._tick)

    def _tick(self):
        """
        Description: The background loop that actually prints the ticking
            counter, once per second, until told to stop.
        Inputs: none. Reads self._stop_event and globals TICK_TEMPLATE,
            TICK_INTERVAL_SECONDS, CLEAR_LINE_WIDTH.
        Outputs: no return value. Writes to stdout as a side effect.
        Dependencies: none.
        Utilities: run as the target of self._thread (started by start()).
        """
        start_time = time.time()
        while not self._stop_event.is_set():
            elapsed = int(time.time() - start_time)
            sys.stdout.write(TICK_TEMPLATE.format(seconds=elapsed))
            sys.stdout.flush()
            self._stop_event.wait(TICK_INTERVAL_SECONDS)   # wakes up instantly on stop()
        sys.stdout.write("\r" + " " * CLEAR_LINE_WIDTH + "\r")
        sys.stdout.flush()

    def start(self):
        """
        Description: Starts the background counter thread.
        Inputs: none.
        Outputs: no return value. Starts self._thread.
        Dependencies: none.
        Utilities: called by execute_query_with_loading().
        """
        self._thread.start()

    def stop(self):
        """
        Description: Signals the background thread to stop and waits for
            it to finish, so the ticking line is fully cleared before
            anything else prints.
        Inputs: none. Sets self._stop_event.
        Outputs: no return value.
        Dependencies: none.
        Utilities: called by execute_query_with_loading().
        """
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join()


def _is_exit_command(user_question):
    """
    Description: Checks if the user typed a word that means "stop the chat".
    Inputs: user_question (string). Reads global EXIT_WORDS.
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by run_chat_loop().
    """
    return user_question.strip().lower() in EXIT_WORDS


def _is_empty(user_question):
    """
    Description: Checks if the user typed nothing (or only spaces).
    Inputs: user_question (string).
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by run_chat_loop().
    """
    return not user_question.strip()


def _print_answer(result):
    """
    Description: Prints the answer of one question.
    Inputs: result (QueryResult). Reads global ANSWER_TEMPLATE.
    Outputs: no return value. Prints to the terminal.
    Dependencies: none.
    Utilities: called by execute_query_with_loading().
    """
    print(ANSWER_TEMPLATE.format(answer=result.answer))


def _print_error(error):
    """
    Description: Prints a friendly error line instead of crashing the chat.
    Inputs: error (an exception). Reads global ERROR_TEMPLATE.
    Outputs: no return value. Prints to the terminal.
    Dependencies: none.
    Utilities: called by execute_query_with_loading().
    """
    print(ERROR_TEMPLATE.format(error=error))


def execute_query_with_loading(query_service, user_question):
    """
    Description: Sends one question to the QueryService while showing a
        loading indicator, then prints the answer. Handles errors so one
        bad query doesn't crash the whole chat loop.
    Inputs: query_service (QueryService), user_question (string). Reads
        globals PLATFORM_CLI, CLI_SESSION_ID.
    Outputs: no return value. Prints the answer (or an error) to stdout.
    Dependencies: calls LoadingIndicator, _print_answer(), _print_error();
        calls query_service.answer_question().
    Utilities: called by run_chat_loop().
    """
    indicator = LoadingIndicator()
    indicator.start()
    try:
        result = query_service.answer_question(user_question, PLATFORM_CLI, CLI_SESSION_ID)
    except Exception as error:
        indicator.stop()
        _print_error(error)
        return
    indicator.stop()
    _print_answer(result)


def run_chat_loop(query_service):
    """
    Description: Runs the terminal shell loop that reads user questions and
        answers them, until the user types 'exit' or 'quit'.
    Inputs: query_service (QueryService). Reads globals WELCOME_MESSAGE,
        EXIT_HINT_MESSAGE, PROMPT_TEXT, GOODBYE_MESSAGE.
    Outputs: no return value. Runs until the user exits.
    Dependencies: calls _is_exit_command(), _is_empty(),
        execute_query_with_loading().
    Utilities: called by main.py.
    """
    print(WELCOME_MESSAGE)
    print(EXIT_HINT_MESSAGE)

    while True:
        user_question = input(PROMPT_TEXT)
        if _is_exit_command(user_question):
            print(GOODBYE_MESSAGE)
            break
        if _is_empty(user_question):
            continue
        execute_query_with_loading(query_service, user_question)