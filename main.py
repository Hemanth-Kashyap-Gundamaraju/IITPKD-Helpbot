from pathlib import Path
from dotenv import load_dotenv

# Must load .env before importing config or pipeline modules
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from backend.pipeline import HelpbotPipeline
import interface.cli as cli


def main():
    """Builds the unified HelpbotPipeline and starts the terminal chat loop."""
    pipeline = HelpbotPipeline()
    cli.run_chat_loop(pipeline)


if __name__ == "__main__":
    main()
