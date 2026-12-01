from backend.utils.response_utils import (
    _extract_answer_text,
    _strip_thinking_tags,
    clean_llm_response,
    split_answer_and_sources,
)


class FakeResponse:
    def __init__(self, content):
        self.content = content


def test_extract_answer_text_with_plain_string():
    response = FakeResponse("Hello world")
    assert _extract_answer_text(response) == "Hello world"


def test_extract_answer_text_with_list_of_blocks():
    response = FakeResponse([{"text": "Hello world"}])
    assert _extract_answer_text(response) == "Hello world"


def test_strip_thinking_tags_removes_think_block():
    raw_text = "<think>internal reasoning here</think>The real answer."
    assert _strip_thinking_tags(raw_text) == "The real answer."


def test_strip_thinking_tags_leaves_normal_text_unchanged():
    raw_text = "Just a normal answer with no thinking tags."
    assert _strip_thinking_tags(raw_text) == raw_text


def test_strip_thinking_tags_handles_multiline_think_block():
    raw_text = "<think>\nline one\nline two\n</think>Final answer here."
    assert _strip_thinking_tags(raw_text) == "Final answer here."


def test_clean_llm_response_end_to_end_with_think_tag():
    response = FakeResponse("<think>reasoning</think>Clean final answer")
    assert clean_llm_response(response) == "Clean final answer"


def test_split_answer_and_sources_extracts_footer():
    text = "The director is Dr. Seshadri.\n\nSources:\nhttps://iitpkd.ac.in/director-1\n- https://iitpkd.ac.in/about"
    body, urls = split_answer_and_sources(text)
    assert body == "The director is Dr. Seshadri."
    assert urls == ["https://iitpkd.ac.in/director-1", "https://iitpkd.ac.in/about"]


def test_split_answer_and_sources_handles_bold_markdown_header():
    text = "Schedule details.\n\n**Sources:**\n\nhttps://iitpkd.ac.in/bus.pdf"
    body, urls = split_answer_and_sources(text)
    assert body == "Schedule details."
    assert urls == ["https://iitpkd.ac.in/bus.pdf"]


def test_split_answer_and_sources_handles_inline_sources_line():
    text = "Auto drivers list.\n\nSources: https://rizwans-campus-hub.vercel.app/, https://iitpkd.ac.in/programs"
    body, urls = split_answer_and_sources(text)
    assert body == "Auto drivers list."
    assert urls == ["https://rizwans-campus-hub.vercel.app/", "https://iitpkd.ac.in/programs"]


def test_split_answer_and_sources_strips_lenticular_brackets_and_markdown():
    text = "Google recruits here 【https://cdc.iitpkd.ac.in/report.pdf】.\n\nSources:\n- 【https://cdc.iitpkd.ac.in/report.pdf】\n- https://iitpkd.ac.in/current-programs*"
    body, urls = split_answer_and_sources(text)
    assert body == "Google recruits here."
    assert urls == ["https://cdc.iitpkd.ac.in/report.pdf", "https://iitpkd.ac.in/current-programs"]
