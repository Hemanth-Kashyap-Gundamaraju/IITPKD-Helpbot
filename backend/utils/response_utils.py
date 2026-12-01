import re
from typing import List, Tuple

THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
CUTOFF_FALLBACK_MESSAGE = (
    "I apologize, but my response was cut off before I could finish my thought. "
    "Please try asking your question again!"
)
SOURCES_BLOCK_PATTERN = re.compile(
    r"\n+\s*(?:#+\s*)?\*{0,2}Sources?\*{0,2}\s*:?\*{0,2}(?:[ \t]+.*|\n.*)?$",
    flags=re.IGNORECASE | re.DOTALL,
)
URL_PATTERN = re.compile(r"https?://[^\s<>)\]\u3010\u3011\"']+")


def _extract_answer_text(response) -> str:
    """Extracts string answer from LangChain LLM response or dictionary block."""
    if hasattr(response, "content"):
        content = response.content
    else:
        content = str(response)

    if isinstance(content, list):
        if not content:
            return ""
        first = content[0]
        return first.get("text", "") if isinstance(first, dict) else str(first)
    return str(content)


def _strip_thinking_tags(text: str) -> str:
    """Strips internal chain-of-thought blocks (<think>...</think>) from reasoning models."""
    text = THINK_TAG_PATTERN.sub("", text)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)

    text = text.strip()
    if not text:
        return CUTOFF_FALLBACK_MESSAGE

    return text


def clean_llm_response(response) -> str:
    """Extracts raw answer text and removes internal reasoning tags."""
    raw_text = _extract_answer_text(response)
    return _strip_thinking_tags(raw_text)


def split_answer_and_sources(text: str) -> Tuple[str, List[str]]:
    """
    Separates any trailing 'Sources:' footer and inline '【URL】' citation tags
    from the body text so UI components render clean prose and clickable source links.
    """
    match = SOURCES_BLOCK_PATTERN.search(text)
    body = text[: match.start()].strip() if match else text.strip()
    footer = match.group(0) if match else ""

    urls: List[str] = []
    seen = set()

    def _add_url(raw_u: str):
        cleaned = raw_u.rstrip(".,;:*")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)

    # Extract inline 【https://...】 citations emitted by reasoning models in body text
    inline_bracket_pat = re.compile(r"\s*【\s*(https?://[^\s<>【】]+)\s*】")
    for inline_u in inline_bracket_pat.findall(body):
        _add_url(inline_u)
    body = inline_bracket_pat.sub("", body)
    body = re.sub(r"\s+([.,;!?])", r"\1", body).strip()

    for url in URL_PATTERN.findall(footer):
        _add_url(url)

    return body, urls
