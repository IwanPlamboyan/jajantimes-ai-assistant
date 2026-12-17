import logging

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from jajantimes_chatbot.api.routes import chat
from jajantimes_chatbot.core.config import settings
from jajantimes_chatbot.core.exceptions import AIServiceError
from jajantimes_chatbot.core.logging import configure_logging

logger = logging.getLogger(__name__)


def _format_validation_error(exc: RequestValidationError) -> str:
    """Format FastAPI/Pydantic validation errors into a clear Indonesian message."""
    messages = []
    for err in exc.errors():
        err_type = err.get("type", "")
        loc = [str(part) for part in err.get("loc", ()) if part != "body"]
        field_name = ".".join(loc) if loc else "input"

        if err_type == "json_invalid":
            messages.append("Format JSON pada body request tidak valid.")
        elif err_type == "missing":
            messages.append(f"Field '{field_name}' wajib diisi.")
        elif err_type == "value_error":
            raw_msg = str(err.get("msg", "")).removeprefix("Value error, ")
            messages.append(raw_msg or f"Nilai field '{field_name}' tidak valid.")
        elif err_type in {"string_type", "list_type"}:
            messages.append(f"Tipe data field '{field_name}' tidak valid.")
        else:
            messages.append(
                f"Input pada field '{field_name}' tidak valid: {err.get('msg', '')}."
            )

    return " ".join(dict.fromkeys(messages)) or "Input request tidak valid."


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    configure_logging(settings.LOG_LEVEL)
    application = FastAPI(title="Jajantimes Chatbot API")

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOW_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": _format_validation_error(exc),
                "error_code": "INVALID_INPUT",
            },
        )

    @application.exception_handler(AIServiceError)
    async def ai_service_exception_handler(
        _request: Request, exc: AIServiceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.user_message,
                "error_code": exc.error_code,
            },
        )

    @application.exception_handler(Exception)
    async def unexpected_exception_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    "Maaf Kak, terjadi kesalahan internal pada server. "
                    "Silakan coba lagi nanti."
                ),
                "error_code": "INTERNAL_ERROR",
            },
        )

    application.include_router(chat.router)
    return application


def main() -> None:
    """Run the JajanTimes Chatbot API server."""
    uvicorn.run("jajantimes_chatbot.main:app", host="0.0.0.0", port=8000, reload=True)


app = create_app()
