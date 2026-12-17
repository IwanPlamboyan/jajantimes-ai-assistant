from fastapi import APIRouter

from jajantimes_chatbot.api.schemas import ChatRequest, ChatResponse
from jajantimes_chatbot.services.gemini_chain import gen_response

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Handle a customer chat query and return the updated conversation history."""
    response, history = gen_response(request.query, request.history)
    return ChatResponse(response=response, history=history)
