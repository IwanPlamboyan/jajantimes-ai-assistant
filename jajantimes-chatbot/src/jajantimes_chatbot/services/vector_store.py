from functools import lru_cache

from google.genai import types
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from jajantimes_chatbot.core.config import settings


def build_http_options(max_attempts: int = 2) -> types.HttpOptions:
    """Build shared timeout and bounded retry HTTP options for Gemini SDK calls."""
    return types.HttpOptions(
        timeout=settings.AI_TIMEOUT_SECONDS * 1000,
        retry_options=types.HttpRetryOptions(
            attempts=max_attempts,
            initial_delay=1.0,
            max_delay=2.0,
        ),
    )


def create_embedding_model(
    http_options: types.HttpOptions | None = None,
) -> GoogleGenerativeAIEmbeddings:
    """Create a configured Google Generative AI embedding client."""
    client_args = {"http_options": http_options} if http_options is not None else None
    return GoogleGenerativeAIEmbeddings(
        model=settings.EMBEDDING_MODEL_NAME,
        google_api_key=settings.GOOGLE_API_KEY,
        output_dimensionality=settings.EMBEDDING_DIMENSION,
        client_args=client_args,
    )


def create_pinecone_client() -> Pinecone:
    """Create a Pinecone SDK client."""
    return Pinecone(api_key=settings.PINECONE_API_KEY)


@lru_cache(maxsize=1)
def get_pinecone_index():
    """Return a cached Pinecone index handle."""
    return create_pinecone_client().Index(settings.PINECONE_INDEX_NAME)


@lru_cache(maxsize=1)
def get_vectorstore() -> PineconeVectorStore:
    """Return a cached LangChain PineconeVectorStore instance."""
    return PineconeVectorStore(
        index=get_pinecone_index(),
        embedding=create_embedding_model(http_options=build_http_options()),
        text_key="jawaban",
        namespace=settings.PINECONE_NAMESPACE,
    )
