import asyncio
from functools import lru_cache
import logging
from typing import Any, NoReturn

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langchain_google_genai._common import GoogleGenerativeAIError
from pinecone.exceptions import PineconeException

from jajantimes_chatbot.core.config import settings
from jajantimes_chatbot.core.exceptions import (
    AIProviderTimeoutError,
    AIQuotaExceededError,
    AIServiceError,
)
from jajantimes_chatbot.core.prompts import (
    MAX_PROMPT_HISTORY_MESSAGES,
    NOT_FOUND_CONTEXT,
    SYSTEM_INSTRUCTION,
    WHATSAPP_ADMIN,
    build_user_prompt,
)
from jajantimes_chatbot.services.vector_store import build_http_options, get_vectorstore

logger = logging.getLogger(__name__)

SCORE_THRESHOLD = 0.68
TOP_K_RESULTS = 3

TIMEOUT_PHRASES = ("timeout", "timed out", "deadline_exceeded", "deadline exceeded")
QUOTA_PHRASES = (
    "429",
    "resource_exhausted",
    "quota",
    "rate limit",
    "too many requests",
)


@lru_cache(maxsize=1)
def get_genai_client() -> genai.Client:
    """Return a cached Google GenAI client configured with request timeout."""
    return genai.Client(
        api_key=settings.GOOGLE_API_KEY,
        http_options=build_http_options(),
    )


def _classify_and_raise_ai_error(exc: Exception, stage: str) -> NoReturn:
    """Map upstream SDK or network errors into user-facing AI service exceptions."""
    logger.exception("Gagal pada tahap %s: %s", stage, exc)

    error_text = str(exc).lower()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    is_timeout = (
        isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException))
        or status_code == 504
        or any(phrase in error_text for phrase in TIMEOUT_PHRASES)
    )
    if is_timeout:
        raise AIProviderTimeoutError() from exc

    is_quota = status_code == 429 or any(
        phrase in error_text for phrase in QUOTA_PHRASES
    )
    if is_quota:
        raise AIQuotaExceededError() from exc

    raise AIServiceError() from exc


def _format_context_entry(index: int, doc: Any) -> str:
    """Format a retrieved vector-store document into prompt context."""
    metadata = getattr(doc, "metadata", {}) or {}
    # PineconeVectorStore pops `text_key` ("jawaban") from metadata into `page_content`.
    jawaban = (getattr(doc, "page_content", "") or metadata.get("jawaban", "")).strip()
    return (
        f"Informasi {index}:\n"
        f"Kategori: {metadata.get('kategori', '')}\n"
        f"Intent: {metadata.get('intent', '')}\n"
        f"Pertanyaan terkait: {metadata.get('pertanyaan', '')}\n"
        f"Jawaban: {jawaban}\n"
        f"Menu: {metadata.get('menu', '')}\n"
        f"Info harga: {metadata.get('info_harga', '')}\n"
        f"Status informasi: {metadata.get('status_info', '')}"
    )


def get_relevant_context(
    query: str,
    k: int = TOP_K_RESULTS,
    score_threshold: float = SCORE_THRESHOLD,
) -> str:
    """Fetch and format relevant knowledge-base entries above the similarity threshold."""
    try:
        results = get_vectorstore().similarity_search_with_score(query, k=k)
    except AIServiceError:
        raise
    except (
        GoogleGenerativeAIError,
        genai_errors.APIError,
        PineconeException,
        httpx.HTTPError,
        TimeoutError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        _classify_and_raise_ai_error(exc, stage="pencarian knowledge base")

    relevant_results = [
        (doc, score) for doc, score in results if score >= score_threshold
    ]
    if not relevant_results:
        return NOT_FOUND_CONTEXT

    return "\n\n".join(
        _format_context_entry(index, doc)
        for index, (doc, _score) in enumerate(relevant_results, start=1)
    )


def gen_response(query: str, history: list[str] | None = None) -> tuple[str, list[str]]:
    """Generate a grounded customer-service response for JajanTimes."""
    recent_history = (history or [])[-MAX_PROMPT_HISTORY_MESSAGES:]
    cleaned_query = query.strip()

    if not cleaned_query:
        answer = (
            "Halo Kak! Ada yang bisa saya bantu seputar menu, harga, "
            "atau pemesanan JajanTimes?"
        )
        return answer, recent_history

    context = get_relevant_context(cleaned_query)
    user_prompt = build_user_prompt(
        query=cleaned_query,
        context=context,
        history=recent_history,
    )

    try:
        response = get_genai_client().models.generate_content(
            model=settings.GEMINI_MODEL_NAME,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
    except AIServiceError:
        raise
    except (
        genai_errors.APIError,
        httpx.HTTPError,
        TimeoutError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        _classify_and_raise_ai_error(exc, stage="pemanggilan model generatif")

    answer = (response.text or "").strip() or (
        "Maaf Kak, saya belum dapat memberikan jawaban. "
        f"Silakan hubungi admin JajanTimes melalui WhatsApp {WHATSAPP_ADMIN}."
    )
    updated_history = recent_history + [
        f"user: {cleaned_query}",
        f"assistant: {answer}",
    ]
    return answer, updated_history
