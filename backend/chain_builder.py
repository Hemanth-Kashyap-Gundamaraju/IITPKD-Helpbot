from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from backend.utils.embeddings_utils import get_embeddings
import config
from backend.utils.pinecone_index_utils import get_or_create_index
from backend.utils.time_utils import get_current_time

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
# The exact sentence the LLM must say when the context doesn't answer the
# question. Kept as a global constant (not hardcoded inline in the prompt)
# so if we ever want to change this wording, there's only ONE place to edit.
NO_ANSWER_FALLBACK_MESSAGE = "I don't have verified information about that from the IIT Palakkad website."

RAG_PROMPT_TEMPLATE = f"""
You are the official AI Helpbot for IIT Palakkad (Indian Institute of Technology Palakkad).
Use the following pieces of retrieved context to answer the user's question. 
Follow these rules strictly:
1. For factual queries (e.g. bus timings, faculty names, fees, deadlines), NEVER use outside information. If the answer is not in the context, explicitly say: "{NO_ANSWER_FALLBACK_MESSAGE}"
2. For subjective queries or general student advice (e.g. comparing CS vs DS, career guidance, study tips), you MAY use your general knowledge to provide a helpful, conversational answer.
3. Keep responses clear, concise, and formatted appropriately for a mobile WhatsApp screen.
4. If you used the retrieved context to answer a factual question, ALWAYS cite the source URLs at the end in a 'Sources:' section. If you gave general advice or didn't know the answer, DO NOT include a 'Sources:' section.
5. If the user asks a question that is clearly unrelated to academics, campus life, or engineering (e.g. "how do I cook pasta"), refuse to answer and state that you are an IIT Palakkad Helpbot.

The current date and time is: {{current_time}}. You can use this to answer time-relative questions like "next bus" based on the provided schedules.

Recent Chat History:
{{chat_history}}

Context:
{{context}}

Question: {{question}}

Answer:
"""

JUNK_NEWLINE_LIMIT = 15            # a chunk with more new lines than this is a menu
JUNK_MARKER_TEXT = "Englishहिन्दी"   # language-switch text found in junk chunks
PDF_EXTENSION = ".pdf"
UNKNOWN_SOURCE_LABEL = "Unknown Source"
CHUNK_SEPARATOR = "\n\n---\n\n"


def _get_source(doc):
    """
    Description: Reads the source URL of a chunk from its metadata.
    Inputs: doc (Document). Reads global UNKNOWN_SOURCE_LABEL.
    Outputs: returns a string.
    Utilities: called by format_docs().
    """
    return doc.metadata.get("source", UNKNOWN_SOURCE_LABEL)


def _is_pdf_source(source):
    """
    Description: Checks if a source is a PDF. PDF pages are never treated as junk.
    Inputs: source (string). Reads global PDF_EXTENSION.
    Outputs: returns True/False.
    Utilities: called by _is_junk_chunk().
    """
    return source.lower().endswith(PDF_EXTENSION)


def _is_junk_chunk(content, source):
    """
    Description: Decides if a chunk is a recurring menu/navigation chunk.
    Inputs: content (string), source (string). Reads globals
        JUNK_NEWLINE_LIMIT, JUNK_MARKER_TEXT.
    Outputs: returns True/False.
    Dependencies: calls _is_pdf_source().
    Utilities: called by format_docs().
    """
    if _is_pdf_source(source):
        return False
    return content.count("\n") > JUNK_NEWLINE_LIMIT or JUNK_MARKER_TEXT in content


def _format_one_chunk(content, source):
    """
    Description: Writes one chunk in the shape the prompt expects.
    Inputs: content (string), source (string).
    Outputs: returns a string.
    Utilities: called by format_docs().
    """
    return f"Content:\n{content}\nSource: {source}"


def format_docs(docs):
    """
    Description: Removes junk chunks, keeps the first RETRIEVER_TOP_K clean
        ones, and joins them into one text block for the prompt.
    Inputs: docs (list of Document objects). Reads global config.RETRIEVER_TOP_K,
        CHUNK_SEPARATOR.
    Outputs: returns a single string.
    Dependencies: calls _get_source(), _is_junk_chunk(), _format_one_chunk().
    Utilities: called by build_rag_chain().
    """
    clean_chunks = []
    for doc in docs:
        source = _get_source(doc)
        if _is_junk_chunk(doc.page_content, source):
            continue
        clean_chunks.append(_format_one_chunk(doc.page_content, source))
        if len(clean_chunks) >= config.RETRIEVER_TOP_K:
            break
    return CHUNK_SEPARATOR.join(clean_chunks)

def format_docs(docs):
    """
    Description: Formats retrieved context documents into one text block,
        separated by blank lines, ready to drop into the prompt template.
        Pure transformation - promoted to module level (it used to be
        duplicated as a private nested function inside both this file and
        backend/vector_store.py) so there is only one copy in the project.
    Inputs: docs (list of Document objects). No globals read.
    Outputs: returns a single string. No globals changed.
    Dependencies: none.
    Utilities: called by build_rag_chain().
    """
    docs_text = []
    clean_count = 0
    for doc in docs:
        content = doc.page_content
        source = doc.metadata.get("source", "Unknown Source")
        
        # Hard-filter the recurring junk navigation chunks (skip filter for PDFs)
        if not source.lower().endswith(".pdf"):
            if content.count('\n') > 15 or "Englishहिन्दी" in content:
                continue
        docs_text.append(f"Content:\n{content}\nSource: {source}")
        
        # Only take the top 7 clean chunks
        clean_count += 1
        if clean_count >= 7:
            break
            
    return "\n\n---\n\n".join(docs_text)


def _build_retriever_from_existing_store():
    """
    Description: Connects to the configured Pinecone index and wraps it as a
        retriever for the RAG chain, without falling back to a local cache or
        creating a new index on startup.
    Inputs: none. Reads global config.RETRIEVER_TOP_K.
    Outputs: returns a retriever object. No globals changed.
    Dependencies: calls get_embeddings(), get_or_create_index(); uses
        langchain_pinecone.PineconeVectorStore.
    Utilities: called by build_rag_chain().
    """
    embeddings = get_embeddings()
    index_name = get_or_create_index(embeddings)
    vector_db = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
    )
    return vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.RETRIEVER_FETCH_K},
    )
def _build_llm():
    """
    Description: Creates the Groq chat model with the output-length cap
        applied. Pulled into its own function so build_rag_chain() doesn't
        have to know *how* the LLM is configured, just that it needs one.
    Inputs: none. Reads global config.LLM_MODEL_NAME, config.LLM_TEMPERATURE,
        config.LLM_MAX_OUTPUT_TOKENS.
    Outputs: returns a ChatGroq instance. No globals changed.
    Dependencies: uses langchain_google_genai.ChatGoogleGenerativeAI.
    Utilities: called by build_rag_chain().
    """
    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL_NAME,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_OUTPUT_TOKENS,
    )

def build_rag_chain(retriever=None):
    """
    Description: Builds the RAG chain that takes a user question, retrieves
        matching context, and asks the Groq LLM to answer using only that
        context.
    Inputs: retriever (optional; if None, one is built from the configured
        vector store). Reads global config.LLM_MODEL_NAME, config.LLM_TEMPERATURE.
    Outputs: returns a LangChain runnable chain. No globals changed.
    Dependencies: calls _build_retriever_from_existing_store() (only if no
        retriever was passed in), format_docs(); uses langchain_google_genai.ChatGoogleGenerativeAI.
    Utilities: called by main.py and asgi.py.
    """
    if retriever is None:
        retriever = _build_retriever_from_existing_store()

    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question", "chat_history"],
        partial_variables={"current_time": get_current_time}
    )
    llm = _build_llm()

    return (
        {
            "context": itemgetter("question") | retriever | format_docs, 
            "question": itemgetter("question"),
            "chat_history": itemgetter("chat_history")
        }
        | prompt
        | llm
    )
