from langchain_google_genai import GoogleGenerativeAIEmbeddings
import config


class EmbeddingsProvider:
    """Singleton factory and manager for Google Generative AI embeddings."""

    def __init__(self):
        self._cached_embeddings = None

    def _create_google_embeddings(self):
        if not config.GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY must be set to initialize embeddings")
        return GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
        )

    def get(self):
        if self._cached_embeddings is None:
            self._cached_embeddings = self._create_google_embeddings()
        return self._cached_embeddings


_provider = EmbeddingsProvider()


def get_embeddings():
    """Returns the shared embeddings instance."""
    return _provider.get()