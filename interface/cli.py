import sys
import threading
import time
from typing import Optional

from backend.pipeline import HelpbotPipeline

CLI_SESSION_ID = "cli_local"
EXIT_WORDS = ("exit", "quit")
TICK_TEMPLATE = "\rThinking... [{seconds}s]"
TICK_INTERVAL_SECONDS = 1
CLEAR_LINE_WIDTH = 30


class LoadingIndicator:
    """Displays a live ticking counter on the terminal while a query is running."""

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._tick, daemon=True)

    def _tick(self):
        start_time = time.time()
        while not self._stop_event.is_set():
            elapsed = int(time.time() - start_time)
            sys.stdout.write(TICK_TEMPLATE.format(seconds=elapsed))
            sys.stdout.flush()
            self._stop_event.wait(TICK_INTERVAL_SECONDS)
        sys.stdout.write("\r" + " " * CLEAR_LINE_WIDTH + "\r")
        sys.stdout.flush()

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join()


def _is_exit_command(user_question: str) -> bool:
    return user_question.strip().lower() in EXIT_WORDS


def _is_empty(user_question: str) -> bool:
    return not user_question.strip()


def execute_query(
    pipeline: HelpbotPipeline,
    user_question: str,
    session_id: str = CLI_SESSION_ID,
):
    """Executes query through HelpbotPipeline with live loading indicator and formatted output."""
    indicator = LoadingIndicator()
    indicator.start()
    try:
        result = pipeline.run(user_question, session_id=session_id, platform="cli")
    except Exception as e:
        indicator.stop()
        print(f"\n[Error] Failed to process query: {e}")
        return
    indicator.stop()

    tag = ""
    if result["escalated"]:
        tag = "[Escalated] "
    elif result["cached"]:
        hit_label = "Semantic Cache Hit" if result["cache_type"] == "semantic" else "Cache Hit"
        tag = f"[{hit_label}] "

    print(f"\n{tag}{result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for url in result["sources"]:
            print(f"  - {url}")
    print(f"({result['latency_ms']} ms)")


def run_chat_loop(pipeline: Optional[HelpbotPipeline] = None):
    """Interactive CLI chat loop."""
    if pipeline is None:
        pipeline = HelpbotPipeline()

    print("=" * 60)
    print("IIT Palakkad AI Assistant (Hybrid BM25+Dense RAG)")
    print("Commands: 'clear' to reset memory, 'exit'/'quit' to stop.")
    print("=" * 60)

    while True:
        try:
            user_question = input("\nQuery: ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if _is_empty(user_question):
            continue
        if _is_exit_command(user_question):
            print("Session closed.")
            break
        if user_question.strip().lower() == "clear":
            pipeline.memory.clear_session(CLI_SESSION_ID)
            print("Conversation memory cleared.")
            continue

        execute_query(pipeline, user_question, session_id=CLI_SESSION_ID)
