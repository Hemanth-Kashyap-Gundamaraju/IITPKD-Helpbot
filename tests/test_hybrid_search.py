from backend.utils.bm25 import BM25Okapi
from backend.utils.reranker import (
    filter_and_rerank_docs,
    is_boilerplate,
    reciprocal_rank_fusion,
    score_content_relevance,
)


def test_bm25_empty_corpus():
    bm25 = BM25Okapi([])
    assert bm25.get_scores("test query") == []
    assert bm25.get_top_n("test query") == []


def test_bm25_keyword_ranking():
    corpus = [
        "The director of IIT Palakkad is Dr. A. Seshadri Sekhar.",
        "Bus timings from Nila to Sahyadri are scheduled regularly.",
        "IIT Palakkad offers undergraduate programs in Computer Science and Data Science.",
    ]
    bm25 = BM25Okapi(corpus)
    top_docs = bm25.get_top_n("director Seshadri", n=1)
    assert len(top_docs) == 1
    assert top_docs[0][0] == 0


def test_reciprocal_rank_fusion():
    list_a = ["doc1", "doc2", "doc3"]
    list_b = ["doc2", "doc1", "doc4"]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60)
    top_keys = [item[0] for item in fused[:2]]
    assert "doc1" in top_keys
    assert "doc2" in top_keys


def test_is_boilerplate_detection():
    assert not is_boilerplate("Dr. A. Seshadri Sekhar assumed charge as Director of IIT Palakkad.")
    assert not is_boilerplate("Short text", source="bus_schedule.pdf")
    menu_clutter = "Home\nAbout\nContact\nAcademics\nAdmissions\nFacilities\nEnglishहिन्दी\nPeople"
    assert is_boilerplate(menu_clutter)


class DummyDoc:
    def __init__(self, content, source="", title=""):
        self.page_content = content
        self.metadata = {"source": source, "title": title}


def test_filter_and_rerank_docs():
    docs = [
        DummyDoc("Home\nAbout Us\nEnglishहिन्दी\nContact\nMenu", "https://iitpkd.ac.in/"),
        DummyDoc("The Director of IIT Palakkad is Dr. A. Seshadri Sekhar.", "https://iitpkd.ac.in/director-1"),
        DummyDoc("Hostel dining and mess facilities are available at Nila campus.", "https://iitpkd.ac.in/hostels"),
    ]

    reranked = filter_and_rerank_docs("director", docs, top_k=2)
    assert len(reranked) >= 1
    assert "Director" in reranked[0].page_content


def test_mmr_diversity_prefers_novel_evidence():
    docs = [
        DummyDoc("Bus timing from Nila to Sahyadri departs at 08:00 AM daily.", "https://iitpkd.ac.in/bus1.pdf"),
        DummyDoc("Bus timing from Nila to Sahyadri departs at 08:00 AM every day.", "https://iitpkd.ac.in/bus2.pdf"),
        DummyDoc("Bus timing from Sahyadri to Nila campus stops at Kanjikode gate.", "https://iitpkd.ac.in/how-reach"),
    ]
    reranked = filter_and_rerank_docs("bus timing nila sahyadri", docs, top_k=2, diversity_lambda=0.5)
    assert len(reranked) == 2
    assert any("Kanjikode" in d.page_content for d in reranked)


def test_url_metadata_boost():
    s_match = score_content_relevance("director profile", "Profile details here", source="https://iitpkd.ac.in/director-1")
    s_plain = score_content_relevance("director profile", "Profile details here", source="https://iitpkd.ac.in/misc")
    assert s_match > s_plain


def test_filter_and_rerank_keeps_distinct_pages_with_shared_site_header():
    shared_banner = (
        "Page: Welcome | Mehta Family School of Data Science and Artificial Intelligence | IIT Palakkad "
        "+91 491 2091201 mfsdsai@iitpkd.ac.in Department of Data Science "
    )
    docs = [
        DummyDoc(
            shared_banner + "Admissions and academic calendar overview for postgraduate students at IIT Palakkad.",
            "https://mfsdsai.iitpkd.ac.in/index.php",
        ),
        DummyDoc(
            shared_banner + "Core Faculty list includes Dr. Garima Shakya, Dr. Koninika Pal, and Dr. Mrinal Kanti Das.",
            "https://mfsdsai.iitpkd.ac.in/faculty.php",
        ),
    ]
    reranked = filter_and_rerank_docs("data science faculty", docs, top_k=5)
    assert len(reranked) == 2
    assert any("faculty.php" in d.metadata["source"] for d in reranked)
