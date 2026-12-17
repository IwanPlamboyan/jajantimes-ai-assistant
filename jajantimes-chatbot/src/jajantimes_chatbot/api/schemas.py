from pydantic import BaseModel, Field, field_validator

MAX_QUERY_LENGTH = 1000
MAX_HISTORY_ITEMS = 50
MAX_HISTORY_ITEM_LENGTH = 2000


class ChatRequest(BaseModel):
    """Incoming payload for the chatbot endpoint."""

    query: str
    history: list[str] = Field(default_factory=list)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Pertanyaan tidak boleh kosong.")
        if len(cleaned) > MAX_QUERY_LENGTH:
            raise ValueError(
                f"Pertanyaan terlalu panjang (maksimal {MAX_QUERY_LENGTH} karakter)."
            )
        return cleaned

    @field_validator("history")
    @classmethod
    def validate_history(cls, value: list[str]) -> list[str]:
        if len(value) > MAX_HISTORY_ITEMS:
            raise ValueError(
                f"Riwayat percakapan terlalu panjang (maksimal {MAX_HISTORY_ITEMS} pesan)."
            )

        cleaned_history = []
        for item in value:
            cleaned_item = item.strip()
            if len(cleaned_item) > MAX_HISTORY_ITEM_LENGTH:
                raise ValueError(
                    "Salah satu pesan di riwayat terlalu panjang "
                    f"(maksimal {MAX_HISTORY_ITEM_LENGTH} karakter)."
                )
            if cleaned_item:
                cleaned_history.append(cleaned_item)
        return cleaned_history


class ChatResponse(BaseModel):
    """Response payload returned by the chatbot endpoint."""

    response: str
    history: list[str]
