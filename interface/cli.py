import sys
import time
import threading
from backend import query_service
from backend.query_service import PLATFORM_CLI
from backend.utils.response_utils import clean_llm_response
from backend.utils.cache_utils import get_response_cache
from backend.utils.analytics import get_query_logger
from backend.utils.escalation import get_escalation_handler

CLI_SESSION_ID = "cli-session"   # one terminal window = one conversation
class LoadingIndicator:
    """
    Description: Shows a live ticking "Thinking... [Ns]" counter on the
        terminal while a slow network call runs in the background. Groups
        together the thread and its stop-signal (the same two pieces of
        data that used to be passed around loose between functions) as
        attributes on one object.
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
        Inputs: none. Reads self._stop_event.
        Outputs: no return value. Writes to stdout as a side effect.
        Dependencies: none.
        Utilities: run as the target of self._thread (started by start()).
        """
        start_time = time.time()
        while not self._stop_event.is_set():
            elapsed = int(time.time() - start_time)
            sys.stdout.write(f"\rThinking... [{elapsed}s]")
            sys.stdout.flush()
            self._stop_event.wait(1)   # instead of time.sleep(1); wakes up instantly on stop()
        sys.stdout.write("\r" + " " * 30 + "\r")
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


def execute_query_with_loading(rag_chain, user_question):
    """
    Description: Runs one question through the RAG chain while showing a
        loading indicator, then prints the cleaned answer. Handles errors
        so one bad query doesn't crash the whole chat loop.
    Inputs: rag_chain (the LangChain runnable), user_question (string).
        No globals read.
    Outputs: no return value. Prints the answer (or an error) to stdout.
    Dependencies: calls LoadingIndicator, clean_llm_response(); calls
        rag_chain.invoke().
    Utilities: called by run_chat_loop().
    """
    indicator = LoadingIndicator()
    try:
        indicator.start()
        result = query_service.answer_question(user_question, PLATFORM_CLI, CLI_SESSION_ID)
        indicator.stop()
        print(f"Answer: {result.answer}")
    except Exception as e:
        indicator.stop()
        print(f"\nAn execution error occurred: {e}")

def run_chat_loop(rag_chain):
    """
    Description: Runs the terminal shell loop that reads user questions and
        answers them, until the user types 'exit' or 'quit'.
    Inputs: rag_chain (the LangChain runnable). No globals read.
    Outputs: no return value. Runs until the user exits.
    Dependencies: calls execute_query_with_loading().
    Utilities: called by main.py.
    """
    print("\n--- Targeted Website Chatbot Initialized (Modular Architecture) ---")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        user_question = input("\nYour Question: ")
        if user_question.lower() in ["exit", "quit"]:
            print("Shutting down chatbot. Goodbye!")
            break

        if not user_question.strip():
            continue

        execute_query_with_loading(rag_chain, user_question)