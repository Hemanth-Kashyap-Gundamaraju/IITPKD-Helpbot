from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

import backend.chain_builder as chain_builder
import interface.cli as cli
from backend.service_factory import build_query_service


def _build_service():
    """
    Description: Builds the RAG chain from the existing Pinecone index and
        wraps it in the QueryService.
    Inputs: none.
    Outputs: returns a QueryService.
    Dependencies: calls chain_builder.build_rag_chain(),
        build_query_service().
    Utilities: called by main().
    """
    rag_chain = chain_builder.build_rag_chain(retriever=None)
    return build_query_service(rag_chain)


def main():
    """
    Description: Builds the service and hands off to the terminal chat loop.
    Inputs: none.
    Outputs: no return value.
    Dependencies: calls _build_service(), interface.cli.run_chat_loop().
    Utilities: called by the `if __name__ == "__main__"` block below.
    """
    cli.run_chat_loop(_build_service())


if __name__ == "__main__":
    main()