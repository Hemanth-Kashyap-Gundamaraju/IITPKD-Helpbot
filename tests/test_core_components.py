import hashlib
import hmac
import importlib
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

import backend.chain_builder as cb
from backend.pipeline import HelpbotPipeline
from backend.utils.analytics import QueryLogger
from backend.utils.cache_utils import SemanticResponseCache
from backend.utils.memory import SessionMemoryManager
from backend.utils.query_utils import (
    contextualize_query,
    expand_institute_query,
    needs_contextual_rewrite,
    split_compound_query,
)
from backend.utils.rate_limiter import SlidingWindowRateLimiter
from whatsapp.whatsapp_sender import WhatsAppSender, extract_incoming_text_message
from whatsapp.whatsapp_utils import (
    format_for_whatsapp,
    split_whatsapp_message,
    verify_webhook_signature,
)


class FakeLLM:
    def __init__(self, reply="Mocked answer"):
        self.reply = reply
        self.calls = 0

    def invoke(self, _prompt):
        self.calls += 1
        return SimpleNamespace(content=self.reply)

    async def ainvoke(self, _prompt):
        self.calls += 1
        return SimpleNamespace(content=self.reply)


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, _query):
        return self.docs


def test_session_memory_sliding_window_and_summary():
    mem = SessionMemoryManager(max_recent_turns=2)
    mem.add_turn("s1", "Q1", "A1")
    mem.add_turn("s1", "Q2", "A2")
    mem.add_turn("s1", "Q3", "A3")

    hist = mem.get_history("s1")
    assert "Earlier conversation summary:" in hist
    assert "Q1" in hist
    assert "Q2" in hist and "Q3" in hist

    mem.clear_session("s1")
    assert mem.get_history("s1") == ""


def test_rate_limiter_enforces_and_resets():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=1)
    assert limiter.check("u1")[0] is True
    assert limiter.check("u1")[0] is True
    allowed, remaining, retry = limiter.check("u1")
    assert allowed is False
    assert remaining == 0
    assert retry >= 1
    assert limiter.check("u2")[0] is True

    time.sleep(1.05)
    assert limiter.check("u1")[0] is True


def test_query_utils_expansion_and_split():
    expanded = expand_institute_query("cse vs ds at iitpkd")
    assert "Computer Science and Engineering" in expanded
    assert "Data Science and Engineering" in expanded
    assert "IIT Palakkad" in expanded

    # Conversational pronoun 'me' should NOT expand to Mechanical Engineering
    no_me = expand_institute_query("tell me about hostels")
    assert "Mechanical Engineering" not in no_me
    yes_me = expand_institute_query("ME vs CE placements")
    assert "Mechanical Engineering" in yes_me
    assert "Civil Engineering" in yes_me
    yes_mme = expand_institute_query("mme seats")
    assert "Materials Engineering" in yes_mme

    parts = split_compound_query("when is the next bus to nila and what are the hostel fees")
    assert len(parts) == 3

    multi_q = split_compound_query("bus timings to nila? hostel fees?")
    assert len(multi_q) == 3

    assert needs_contextual_rewrite("what about his email?", "User: Who is director?") is True
    assert needs_contextual_rewrite("who is director?", "") is False

    rewritten = contextualize_query(
        "what is his email?",
        "User: Who is the Director?\nAssistant: Dr. Seshadri Sekhar",
        llm=FakeLLM("What is Dr. Seshadri Sekhar's email?"),
    )
    assert "Seshadri" in rewritten

    from backend.utils.web_search import _normalize_web_query

    norm_ex = _normalize_web_query("Who is the Ex-Director of IIT Palakkad")
    assert "former founding director" in norm_ex.lower()


def test_whatsapp_utils_formatting_splitting_and_signature():
    md = "### Bus Schedule\n**Nila to Sahyadri** — see [PDF](https://iitpkd.ac.in/bus.pdf)"
    wa = format_for_whatsapp(md)
    assert "*Bus Schedule*" in wa
    assert "*Nila to Sahyadri*" in wa
    assert "PDF (https://iitpkd.ac.in/bus.pdf)" in wa

    long_msg = ("line of text\n" * 500).strip()
    chunks = split_whatsapp_message(long_msg, max_length=3800)
    assert len(chunks) >= 2
    assert all(len(c) <= 3800 for c in chunks)

    secret = "my-meta-secret"
    body = b'{"hello":"world"}'
    sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    assert verify_webhook_signature(body, sig, secret) is True
    assert verify_webhook_signature(body, "sha256=deadbeef", secret) is False

    sender = WhatsAppSender(token=None, phone_number_id=None)
    assert sender.is_configured is False

    payload = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{"from": "919999999999", "text": {"body": "bus timings"}}]
                }
            }]
        }]
    }
    assert extract_incoming_text_message(payload) == ("bus timings", "919999999999")


def test_pipeline_end_to_end_and_cache_hit(monkeypatch, tmp_path):
    monkeypatch.setattr(cb, "_corpus_bm25", cb.LocalCorpusBM25(tmp_path / "missing.json"))

    doc = SimpleNamespace(
        page_content="Dr. A. Seshadri Sekhar is the Director of IIT Palakkad.",
        metadata={"source": "https://iitpkd.ac.in/director-1"},
    )
    llm = FakeLLM("Dr. A. Seshadri Sekhar is the Director.")
    cache = SemanticResponseCache(db_path=str(tmp_path / "cache.db"))
    logger = QueryLogger(db_path=str(tmp_path / "analytics.db"))

    pipe = HelpbotPipeline(
        retriever=FakeRetriever([doc]),
        llm=llm,
        fallback_llm=FakeLLM("Dr. A. Seshadri Sekhar is the Director."),
        cache=cache,
        logger=logger,
        memory=SessionMemoryManager(),
    )

    res1 = pipe.run("Who is the Director of IIT Palakkad?", session_id="t1", platform="test")
    assert res1["cached"] is False
    assert res1["sources"] == ["https://iitpkd.ac.in/director-1"]
    assert llm.calls == 1

    greet = pipe.run("hi", session_id="t1", platform="test")
    assert greet["sources"] == []
    assert llm.calls == 1

    # Verify CRAG web fallback activates when internal RAG returns fallback message
    from backend.chain_builder import NO_ANSWER_FALLBACK_MESSAGE

    class CragSequenceLLM:
        def invoke(self, prompt_text):
            if "Sunil Kumar" in str(prompt_text):
                return SimpleNamespace(content="Founding director was Prof. P. B. Sunil Kumar.")
            return SimpleNamespace(content=NO_ANSWER_FALLBACK_MESSAGE)

    crag_pipe = HelpbotPipeline(
        retriever=FakeRetriever([]),
        llm=CragSequenceLLM(),
        fallback_llm=FakeLLM("who is ex director of iitpkd"),
        cache=SemanticResponseCache(db_path=str(tmp_path / "crag_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "crag_ana.db")),
        memory=SessionMemoryManager(),
        web_search_fn=lambda q: [{"title": "Sunil Kumar", "snippet": "Founding director", "url": "https://en.wikipedia.org/wiki/P._B._Sunil_Kumar"}],
        enable_web_fallback=True,
    )
    crag_res = crag_pipe.run("who is ex director of iitpkd", session_id="t_crag", platform="test")
    assert crag_res["crag_fallback"] is True
    assert "https://en.wikipedia.org/wiki/P._B._Sunil_Kumar" in crag_res["sources"]

    res2 = pipe.run("Who is the Director of IIT Palakkad?", session_id="t1", platform="test")
    assert res2["cached"] is True
    assert res2["cache_type"] == "exact"
    assert llm.calls == 1

    esc = pipe.run("my hostel room is not allotted", session_id="t1", platform="test")
    assert esc["escalated"] is True
    assert "hostelmanager@iitpkd.ac.in" in esc["answer"]


def test_deterministic_bus_schedule_resolver(tmp_path):
    from datetime import datetime
    from backend.utils.bus_schedule import resolve_bus_query

    sun_evening = datetime(2026, 11, 29, 19, 43)  # Sunday 7:43 PM
    s2n = resolve_bus_query("when is next bus from sahyadri to nila", now=sun_evening)
    assert "8:15 PM" in s2n and "9:15 PM" in s2n

    n2s = resolve_bus_query("when is next bus from nila to sahyadri", now=sun_evening)
    assert "8:00 PM" in n2s and "8:30 PM" in n2s

    to_town = resolve_bus_query("when is next bus to palakkad town", now=sun_evening)
    assert "No buses run" in to_town and "opposite direction" in to_town

    from_town = resolve_bus_query("when is next bus from stadium bus stand to iit", now=sun_evening)
    assert "9:30 PM" in from_town and "Route 8" in from_town

    wp_all = resolve_bus_query("wise park junction bus timings", now=sun_evening)
    assert "8:30 AM" in wp_all and "6:45 PM" in wp_all and "No Wise Park service" in wp_all

    sat_ev = resolve_bus_query("next bus from nila to sahyadri", now=datetime(2026, 11, 28, 18, 45))
    assert "7:00 PM" in sat_ev and "7:30 PM" in sat_ev

    # ALL bus queries inside HelpbotPipeline (simple & constrained) use the LLM + full structured timetable
    from backend.utils.bus_schedule import get_structured_bus_context

    captured_prompts = []

    class CapturingBusLLM:
        def invoke(self, text):
            captured_prompts.append(str(text))
            return SimpleNamespace(content="Next Sahyadri to Nila bus after 10:07 AM tomorrow is at 10:20 AM.")

    bus_pipe = HelpbotPipeline(
        retriever=FakeRetriever([]),
        llm=CapturingBusLLM(),
        fallback_llm=CapturingBusLLM(),
        cache=SemanticResponseCache(db_path=str(tmp_path / "bus_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "bus_ana.db")),
        memory=SessionMemoryManager(),
        enable_web_fallback=False,
    )
    simple_bus = bus_pipe.run("when is next bus to nila in the evening", session_id="s_bus", platform="test")
    assert "Official IIT Palakkad Bus Schedule" in captured_prompts[0]
    assert simple_bus["sources"] == ["https://iitpkd.ac.in/sites/default/files/2026-08/1591d7d7-ad08-41d7-88ca-25658c145acc.pdf"]

    bus_res = bus_pipe.run("next bus to nila from sahayadri after 10:07 am tmrw", session_id="s_bus", platform="test")
    assert "10:20 AM" in bus_res["answer"]
    assert "Official IIT Palakkad Bus Schedule" in captured_prompts[-1]
    assert "10:20 AM" in get_structured_bus_context()


def test_fastapi_endpoints_integration(monkeypatch, tmp_path):
    monkeypatch.setenv("PINECONE_API_KEY", "dummy-key")
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "verify-123")
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "")
    monkeypatch.setattr(cb, "_corpus_bm25", cb.LocalCorpusBM25(tmp_path / "missing.json"))

    import config
    importlib.reload(config)

    import asgi
    asgi = importlib.reload(asgi)

    doc = SimpleNamespace(
        page_content="Nila to Sahyadri bus leaves at 1:55 PM.",
        metadata={"source": "https://iitpkd.ac.in/bus.pdf"},
    )
    fake_pipe = HelpbotPipeline(
        retriever=FakeRetriever([doc]),
        llm=FakeLLM("Next bus is at 1:55 PM."),
        fallback_llm=FakeLLM("Next bus is at 1:55 PM."),
        cache=SemanticResponseCache(db_path=str(tmp_path / "api_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "api_analytics.db")),
        memory=SessionMemoryManager(),
    )
    asgi._pipeline = fake_pipe
    asgi.rate_limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=60)

    client = TestClient(asgi.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "IIT Palakkad Student Assistant" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Non-time-sensitive query hits cache across Web & WhatsApp
    r_chat = client.post("/chat", json={"message": "who is the director", "session_id": "s_api"})
    assert r_chat.status_code == 200
    payload = r_chat.json()
    assert payload["status"] == "success"
    assert payload["sources"] == ["https://iitpkd.ac.in/bus.pdf"]

    r_fb = client.post("/feedback", json={"query_id": payload["query_id"], "rating": 1, "platform": "web"})
    assert r_fb.status_code == 200

    r_ana = client.get("/analytics")
    assert r_ana.status_code == 200
    assert r_ana.json()["stats"]["total_queries"] == 1
    assert r_ana.json()["stats"]["feedback_positive"] == 1

    r_wh_ok = client.get("/webhook?hub.mode=subscribe&hub.verify_token=verify-123&hub.challenge=999")
    assert r_wh_ok.status_code == 200
    assert r_wh_ok.text == "999"

    r_wh_bad = client.get("/webhook?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=999")
    assert r_wh_bad.status_code == 403

    wh_body = {
        "entry": [{
            "changes": [{
                "value": {
                    "messages": [{"from": "911234567890", "text": {"body": "who is the director"}}]
                }
            }]
        }]
    }
    r_wh_post = client.post("/webhook", json=wh_body)
    assert r_wh_post.status_code == 200
    assert r_wh_post.json()["cached"] is True

    # Time-sensitive "next bus" query intentionally bypasses cache
    r_bus1 = client.post("/chat", json={"message": "next bus to nila", "session_id": "s_bus"})
    r_bus2 = client.post("/chat", json={"message": "next bus to nila", "session_id": "s_bus"})
    assert r_bus1.json()["cached"] is False
    assert r_bus2.json()["cached"] is False


def test_merged_provider_routing_cutoff_guard_and_corpus_sync(monkeypatch, tmp_path):
    from datetime import timedelta
    from backend.utils.response_utils import CUTOFF_FALLBACK_MESSAGE
    from backend.utils.time_utils import get_institute_now
    from backend.DatabaseBuilder import vector_store
    from interface.cli import LoadingIndicator

    monkeypatch.setattr(cb, "_corpus_bm25", cb.LocalCorpusBM25(tmp_path / "missing.json"))

    # 1. Institute clock always resolves in IST (+05:30)
    ist_now = get_institute_now()
    assert ist_now.utcoffset() == timedelta(hours=5, minutes=30)

    # 2. build_llm routes gemini models vs Groq models cleanly
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq-key")
    import config as cfg
    monkeypatch.setattr(cfg, "GOOGLE_API_KEY", "dummy-google-key")

    captured_calls = []

    class DummyModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(cb, "ChatGoogleGenerativeAI", lambda **kw: captured_calls.append(("gemini", kw)) or DummyModel(**kw))
    monkeypatch.setattr(cb, "ChatGroq", lambda **kw: captured_calls.append(("groq", kw)) or DummyModel(**kw))

    cb.build_llm("gemini-3.1-flash-lite")
    cb.build_llm("openai/gpt-oss-120b")
    assert captured_calls[0][0] == "gemini"
    assert captured_calls[0][1]["max_retries"] == 0
    assert captured_calls[1][0] == "groq"
    assert HelpbotPipeline._extract_retry_delay(RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier PerDay retry in 12h")) is None

    # 3. Pipeline refuses to cache truncated cutoff responses
    pipe = HelpbotPipeline(
        retriever=FakeRetriever([SimpleNamespace(page_content="Fact", metadata={"source": "https://iitpkd.ac.in/x"})]),
        llm=FakeLLM("<think>cut off without closing"),
        fallback_llm=FakeLLM("<think>still cut off"),
        cache=SemanticResponseCache(db_path=str(tmp_path / "cut_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "cut_ana.db")),
        memory=SessionMemoryManager(),
        enable_web_fallback=False,
    )
    res_cut = pipe.run("tell me something obscure", session_id="s_cut", platform="test")
    assert res_cut["answer"] == CUTOFF_FALLBACK_MESSAGE
    assert pipe.cache.get("tell me something obscure") is None

    # 4. LoadingIndicator starts and stops cleanly without hanging
    ind = LoadingIndicator()
    ind.start()
    ind.stop()

    # 5. vector_store._persist_corpus_locally writes valid JSON corpus
    monkeypatch.setattr(cfg, "PROJECT_ROOT", tmp_path)
    doc = SimpleNamespace(page_content="Test campus notice 2026", metadata={"source": "https://iitpkd.ac.in/notice"})
    vector_store._persist_corpus_locally([doc])
    corpus_file = tmp_path / "data" / "chunks_corpus.json"
    assert corpus_file.exists()
    assert "Test campus notice 2026" in corpus_file.read_text(encoding="utf-8")


def test_weak_retrieval_crag_rate_limit_retry_and_bm25_boilerplate_filter(monkeypatch, tmp_path):
    # 1. LocalCorpusBM25 skips boilerplate HTML menu chunks while retaining real content
    import json as _json

    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        _json.dumps([
            {"page_content": "Home\nAbout\nEnglishहिन्दी\nAdmissions\nContact", "metadata": {"source": "https://iitpkd.ac.in/menu"}},
            {"page_content": "Central Instrumentation Facility (CIF) houses XRD and SEM at Nila campus.", "metadata": {"source": "https://cif.iitpkd.ac.in"}},
        ]),
        encoding="utf-8",
    )
    bm25 = cb.LocalCorpusBM25(corpus_path)
    assert bm25.size() == 1
    assert "Central Instrumentation Facility" in bm25.search("CIF Nila campus", k=5)[0].page_content

    monkeypatch.setattr(cb, "_corpus_bm25", bm25)

    # 2. Weak retrieval coverage triggers auto-CRAG even if initial LLM guesses without fallback phrase
    off_topic_doc = SimpleNamespace(
        page_content="Amul Cafe serves snacks near Sangraha until 11 PM.",
        metadata={"source": "https://iitpkd.ac.in/food"},
    )

    class GuessingOrCragLLM:
        def invoke(self, prompt_text):
            if "External Web Search Results" in str(prompt_text):
                return SimpleNamespace(content="NIRF 2025 Engineering Rank of IIT Palakkad is 64.")
            return SimpleNamespace(content="Amul Cafe is near Sangraha.")

    weak_pipe = HelpbotPipeline(
        retriever=FakeRetriever([off_topic_doc]),
        llm=GuessingOrCragLLM(),
        fallback_llm=GuessingOrCragLLM(),
        cache=SemanticResponseCache(db_path=str(tmp_path / "weak_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "weak_ana.db")),
        memory=SessionMemoryManager(),
        web_search_fn=lambda q: [{"title": "NIRF 2025", "snippet": "Rank 64", "url": "https://www.nirfindia.org/2025"}],
        enable_web_fallback=True,
    )
    weak_res = weak_pipe.run("What is the NIRF 2025 engineering ranking of IIT Palakkad?", session_id="s_weak", platform="test")
    assert weak_res["crag_fallback"] is True
    assert "64" in weak_res["answer"]

    # Out-of-domain refusals must NOT trigger CRAG even when retrieved docs are unrelated
    ood_pipe = HelpbotPipeline(
        retriever=FakeRetriever([off_topic_doc]),
        llm=FakeLLM("I only assist with IIT Palakkad-related queries."),
        fallback_llm=FakeLLM("I only assist with IIT Palakkad-related queries."),
        cache=SemanticResponseCache(db_path=str(tmp_path / "ood_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "ood_ana.db")),
        memory=SessionMemoryManager(),
        web_search_fn=lambda q: [{"title": "Should not run", "snippet": "X", "url": "https://example.com"}],
        enable_web_fallback=True,
    )
    ood_res = ood_pipe.run("What is the tuition fee of IIT Bombay?", session_id="s_ood", platform="test")
    assert ood_res["crag_fallback"] is False
    assert ood_res["sources"] == []

    # 3. _invoke_with_fallback retries transient 429 rate-limit errors cleanly without crashing
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda _: None)

    class FailingPrimary:
        def invoke(self, _):
            raise RuntimeError("primary overloaded")

    class FlakyFallback:
        def __init__(self):
            self.calls = 0

        def invoke(self, _):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Error code: 429 - rate_limit_exceeded. Please try again in 0.1s.")
            return SimpleNamespace(content="Recovered after backoff.")

    flaky_fb = FlakyFallback()
    retry_pipe = HelpbotPipeline(
        retriever=FakeRetriever([off_topic_doc]),
        llm=FailingPrimary(),
        fallback_llm=flaky_fb,
        cache=SemanticResponseCache(db_path=str(tmp_path / "retry_cache.db")),
        logger=QueryLogger(db_path=str(tmp_path / "retry_ana.db")),
        memory=SessionMemoryManager(),
        enable_web_fallback=False,
    )
    assert retry_pipe._invoke_with_fallback("prompt") == "Recovered after backoff."
    assert flaky_fb.calls == 2

    # 4. Acronym expansion covers cif/hpc/techin/bog
    expanded = expand_institute_query("where is cif and bog")
    assert "Central Instrumentation Facility" in expanded
    assert "Board of Governors" in expanded

