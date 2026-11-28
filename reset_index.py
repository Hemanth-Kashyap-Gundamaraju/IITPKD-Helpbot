from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from backend.utils.embeddings_utils import get_embeddings
from backend.utils.pinecone_index_utils import get_or_create_index, clear_index

CONFIRM_WORD = "yes"
WARNING_MESSAGE = (
    "This will DELETE ALL chunks from the Pinecone index '{name}'.\n"
    "The bot will know nothing until you run update_database.py and "
    "ingest_pdf.py again."
)


def _ask_for_confirmation(index_name):
    """
    Description: Shows a warning and asks the user to type the confirm word.
    Inputs: index_name (string). Reads globals WARNING_MESSAGE, CONFIRM_WORD.
    Outputs: returns True only if the user typed the confirm word.
    Utilities: called by reset_index().
    """
    print(WARNING_MESSAGE.format(name=index_name))
    answer = input(f"Type '{CONFIRM_WORD}' to continue: ")
    return answer.strip().lower() == CONFIRM_WORD


def reset_index():
    """
    Description: Empties the Pinecone index after the user confirms.
    Inputs: none. No globals read directly.
    Outputs: no return value.
    Dependencies: calls get_embeddings(), get_or_create_index(),
        _ask_for_confirmation(), clear_index().
    Utilities: called by the __main__ block below.
    """
    index_name = get_or_create_index(get_embeddings())
    if not _ask_for_confirmation(index_name):
        print("Cancelled. Nothing was deleted.")
        return
    clear_index(index_name)
    print("Index cleared.")


if __name__ == "__main__":
    reset_index()