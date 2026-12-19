import logging

from fastapi import APIRouter

from jajantimes_chatbot.api.schemas import ChatRequest, ChatResponse
from jajantimes_chatbot.core.prompts import MAX_PROMPT_HISTORY_MESSAGES, WHATSAPP_ADMIN
from jajantimes_chatbot.services.gemini_chain import gen_response
from jajantimes_chatbot.services.intent_classifier import predict_intent

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Handle a customer chat query and return the updated conversation history."""
    message = request.query.strip()
    intent = predict_intent(message)
    logger.info("Intent terdeteksi: %s", intent)

    if intent == "complaint":
        recent_history = (request.history or [])[-MAX_PROMPT_HISTORY_MESSAGES:]
        answer = (
            "Mohon maaf atas ketidaknyamanan yang kamu alami. "
            "Chatbot belum dapat meneruskan keluhan secara langsung "
            "kepada pemilik JajanTimes. Silakan hubungi kanal resmi "
            f"yang telah dikonfirmasi atau bisa menghubungi nomor WhatsApp {WHATSAPP_ADMIN}."
        )
        updated_history = recent_history + [
            f"user: {message}",
            f"assistant: {answer}",
        ]
        return ChatResponse(response=answer, history=updated_history)

    response, history = gen_response(request.query, request.history)
    return ChatResponse(response=response, history=history)
