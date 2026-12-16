class AIServiceError(Exception):
    """Base error for upstream AI or vector store failures."""

    status_code = 503
    error_code = "AI_SERVICE_UNAVAILABLE"

    def __init__(self, user_message: str | None = None):
        self.user_message = user_message or (
            "Maaf Kak, layanan AI sedang mengalami gangguan sementara. "
            "Silakan coba lagi beberapa saat lagi atau hubungi admin JajanTimes."
        )
        super().__init__(self.user_message)


class AIQuotaExceededError(AIServiceError):
    """Raised when the AI service hits free-tier or rate-limit quota."""

    status_code = 429
    error_code = "QUOTA_EXCEEDED"

    def __init__(self, user_message: str | None = None):
        super().__init__(
            user_message
            or (
                "Maaf Kak, layanan AI sedang mencapai batas kuota penggunaan sementara. "
                "Silakan coba beberapa saat lagi atau hubungi admin JajanTimes."
            )
        )


class AIProviderTimeoutError(AIServiceError):
    """Raised when the AI or embedding service responds too slowly."""

    status_code = 504
    error_code = "AI_TIMEOUT"

    def __init__(self, user_message: str | None = None):
        super().__init__(
            user_message
            or (
                "Maaf Kak, layanan AI sedang merespons terlalu lambat. "
                "Silakan coba lagi beberapa saat lagi atau hubungi admin JajanTimes."
            )
        )
