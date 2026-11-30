import uuid
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from backend.chain_builder import get_corpus_size
from backend.pipeline import HelpbotPipeline

st.set_page_config(page_title="IITPKD Student Assistant", page_icon="🎓", layout="centered")
st.title("IIT Palakkad Student Assistant 🎓")
st.caption("Campus schedules, faculty directory, and academics powered by Hybrid BM25 + Dense RAG.")


@st.cache_resource
def get_pipeline() -> HelpbotPipeline:
    return HelpbotPipeline()


try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"Failed to initialize RAG pipeline: {e}")
    st.stop()

if "session_id" not in st.session_state:
    st.session_state.session_id = f"st_{uuid.uuid4().hex[:10]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("System Telemetry")
    stats = pipeline.logger.get_stats()
    cache_stats = pipeline.cache.stats()

    col1, col2 = st.columns(2)
    col1.metric("Queries", stats["total_queries"])
    col2.metric("Cache Hit Rate", f"{round(stats['hit_rate'] * 100)}%")

    col3, col4 = st.columns(2)
    col3.metric("Semantic Hits", cache_stats.get("semantic_hits", 0))
    col4.metric("Corpus Chunks", get_corpus_size())

    st.metric("Avg Latency", f"{stats['avg_response_time_ms']} ms")

    if st.button("Reset Conversation", use_container_width=True):
        pipeline.memory.clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear Semantic Cache", use_container_width=True):
        pipeline.cache.clear()
        st.success("Cache cleared.")


for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            meta = message.get("meta", {})
            sources = meta.get("sources") or []
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for url in sources:
                        st.markdown(f"- [{url}]({url})")
            qid = meta.get("query_id")
            if qid is not None:
                c1, c2, _ = st.columns([1, 1, 6])
                if c1.button("Helpful", key=f"up_{idx}_{qid}"):
                    pipeline.logger.log_feedback(qid, 1, platform="streamlit_web")
                    st.toast("Feedback saved")
                if c2.button("Report", key=f"down_{idx}_{qid}"):
                    pipeline.logger.log_feedback(qid, -1, platform="streamlit_web")
                    st.toast("Issue flagged")

if prompt := st.chat_input("Enter your query (e.g., next bus to Nila, director, hostel rules)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                result = pipeline.run(
                    prompt,
                    session_id=st.session_state.session_id,
                    platform="streamlit_web",
                )
                prefix = ""
                if result["escalated"]:
                    prefix = "🚨 **[Escalated to Office]**\n\n"
                elif result["cached"]:
                    label = "Semantic Cache Hit" if result["cache_type"] == "semantic" else "Cached Response"
                    prefix = f"⚡ *({label} - {result['latency_ms']:.0f} ms)*\n\n"

                rendered = f"{prefix}{result['answer']}"
                st.markdown(rendered)
                if result["sources"]:
                    with st.expander(f"Sources ({len(result['sources'])})"):
                        for url in result["sources"]:
                            st.markdown(f"- [{url}]({url})")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": rendered,
                    "meta": result,
                })
            except Exception as e:
                err_msg = f"Error generating answer: {e}"
                st.markdown(err_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_msg,
                    "meta": {},
                })
