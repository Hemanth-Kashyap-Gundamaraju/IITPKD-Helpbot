import importlib


def test_build_retriever_uses_pinecone_without_local_cache(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "dummy-key")
    monkeypatch.delenv("APP_ENV", raising=False)

    import config

    config = importlib.reload(config)

    import backend.chain_builder as chain_builder

    chain_builder = importlib.reload(chain_builder)

    class DummyStore:
        def as_retriever(self, search_kwargs, **kwargs):
            return {"search_kwargs": search_kwargs, "used": True}

    captured = {}

    def fake_pinecone_vector_store(index_name, embedding):
        captured["index_name"] = index_name
        captured["embedding"] = embedding
        return DummyStore()

    monkeypatch.setattr(chain_builder, "get_embeddings", lambda: object())
    monkeypatch.setattr(
        chain_builder,
        "get_or_create_index",
        lambda emb: config.PINECONE_INDEX_NAME,
    )
    monkeypatch.setattr(
        chain_builder,
        "PineconeVectorStore",
        fake_pinecone_vector_store,
    )

    retriever = chain_builder._build_retriever_from_existing_store()

    assert retriever["used"] is True
    assert captured["index_name"] == config.PINECONE_INDEX_NAME
    assert "embedding" in captured


def test_find_matching_index_falls_back_when_embed_query_hits_quota(monkeypatch):
    from backend.utils import pinecone_index_utils
    import config

    class BrokenQuotaEmb:
        def embed_query(self, text):
            raise RuntimeError("429 Quota exceeded")

    class DummyClient:
        def list_indexes(self):
            return [{"name": f"{config.PINECONE_INDEX_NAME}-3072"}]

        def describe_index(self, name):
            return {"name": name, "dimension": 3072}

    name, dim = pinecone_index_utils._find_matching_index_name(DummyClient(), BrokenQuotaEmb())
    assert name == f"{config.PINECONE_INDEX_NAME}-3072"
    assert dim == 3072


def test_retrieve_hybrid_docs_falls_back_to_bm25_when_dense_fails(monkeypatch):
    from langchain_core.documents import Document
    import backend.chain_builder as chain_builder

    class QuotaFailingRetriever:
        def invoke(self, query):
            raise RuntimeError("429 EmbedContentRequestsPerDay exceeded")

    fake_doc = Document(
        page_content="Mehta Family School of Data Science and AI faculty includes Prof. Narayanan C Krishnan.",
        metadata={"source": "https://mfsdsai.iitpkd.ac.in/faculty.php"},
    )
    monkeypatch.setattr(chain_builder._corpus_bm25, "search", lambda q, k=35: [fake_doc])

    docs = chain_builder.retrieve_hybrid_docs("ds faculty", QuotaFailingRetriever(), top_k=5)
    assert len(docs) == 1
    assert "Narayanan C Krishnan" in docs[0].page_content
