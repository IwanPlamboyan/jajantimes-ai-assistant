import hashlib
import logging
from pathlib import Path
import time
from typing import Any

import pandas as pd
from pinecone import ServerlessSpec
from tqdm.auto import tqdm

from jajantimes_chatbot.core.config import BASE_DIR, settings
from jajantimes_chatbot.core.logging import configure_logging
from jajantimes_chatbot.services.vector_store import (
    create_embedding_model,
    create_pinecone_client,
)

logger = logging.getLogger(__name__)

BATCH_SIZE = 20
MAX_RETRIES = 3
WAIT_SECONDS = 65

DATASET_PATH = BASE_DIR / "data" / "Dataset_AI_Question.txt"
METADATA_FIELDS = (
    "kategori",
    "intent",
    "pertanyaan",
    "jawaban",
    "menu",
    "info_harga",
    "status_info",
)
REQUIRED_COLUMNS = ("id", *METADATA_FIELDS)

DAILY_QUOTA_PHRASES = ("per day", "per_day", "daily limit", "daily quota")


def safe_text(value: object) -> str:
    """Convert empty or null values into an empty string."""
    if value is None or pd.isna(value):
        return ""

    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def build_text(row: pd.Series) -> str:
    """Build the combined text representation used for embedding."""
    return (
        f"Kategori: {safe_text(row.get('kategori'))}\n"
        f"Intent: {safe_text(row.get('intent'))}\n"
        f"Pertanyaan: {safe_text(row.get('pertanyaan'))}\n"
        f"Jawaban: {safe_text(row.get('jawaban'))}\n"
        f"Menu: {safe_text(row.get('menu'))}\n"
        f"Info harga: {safe_text(row.get('info_harga'))}\n"
        f"Status info: {safe_text(row.get('status_info'))}"
    )


def text_hash(text: str) -> str:
    """Return a SHA-256 hash to detect changed FAQ entries."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_pinecone_index():
    """Ensure the configured Pinecone index exists and return its handle."""
    pc = create_pinecone_client()
    existing_indexes = [item["name"] for item in pc.list_indexes()]

    if settings.PINECONE_INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=settings.EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.PINECONE_INDEX_NAME)


def embed_with_retry(embed_model, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts, retrying transient rate limits but failing fast on daily quota."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return embed_model.embed_documents(texts)
        except Exception as exc:
            error_message = str(exc).lower()
            is_rate_limit = "429" in error_message or "resource_exhausted" in error_message
            if not is_rate_limit:
                raise

            if any(phrase in error_message for phrase in DAILY_QUOTA_PHRASES):
                raise RuntimeError(
                    "Kuota embedding harian terlampaui. "
                    "Hentikan proses dan periksa kuota Google AI."
                ) from exc

            if attempt == MAX_RETRIES:
                raise

            wait = WAIT_SECONDS * attempt
            logger.warning(
                "Rate limit sementara. Mencoba lagi dalam %d detik (%d/%d).",
                wait,
                attempt,
                MAX_RETRIES,
            )
            time.sleep(wait)

    raise RuntimeError("Gagal melakukan embedding setelah percobaan ulang.")


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and validate the semicolon-delimited FAQ dataset."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {dataset_path}")

    data = pd.read_csv(dataset_path, sep=";", dtype=str)
    data.columns = data.columns.str.strip().str.lower()

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan di dataset: {missing_columns}")

    if data["id"].isna().any() or (data["id"].str.strip() == "").any():
        raise ValueError("Ditemukan baris dengan ID kosong.")

    data["id"] = data["id"].str.strip()
    if data["id"].duplicated().any():
        raise ValueError("Ditemukan ID FAQ duplikat di dataset.")

    return data


def _build_faq_record(row: pd.Series) -> dict[str, Any]:
    """Build an embedding payload and metadata dictionary from a FAQ row."""
    faq_id = safe_text(row["id"])
    text = build_text(row)
    metadata = {"id": faq_id, **{field: safe_text(row.get(field)) for field in METADATA_FIELDS}}
    metadata["text_hash"] = text_hash(text)
    return {"id": faq_id, "text": text, "metadata": metadata}


def _filter_changed_records(
    records: list[dict[str, Any]], index
) -> tuple[list[dict[str, Any]], int]:
    """Return only records that are new or whose content hash changed."""
    existing = index.fetch(
        ids=[record["id"] for record in records],
        namespace=settings.PINECONE_NAMESPACE,
    )

    changed_records: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        existing_vector = existing.vectors.get(record["id"])
        existing_hash = (
            existing_vector.metadata.get("text_hash")
            if existing_vector is not None and existing_vector.metadata
            else None
        )
        if existing_hash == record["metadata"]["text_hash"]:
            skipped += 1
        else:
            changed_records.append(record)

    return changed_records, skipped


def _upsert_records(records: list[dict[str, Any]], index, embed_model) -> None:
    """Embed and upsert modified FAQ records to Pinecone."""
    if not records:
        return

    embeddings = embed_with_retry(
        embed_model,
        [record["text"] for record in records],
    )
    vectors_to_upsert = [
        {
            "id": record["id"],
            "values": embedding,
            "metadata": record["metadata"],
        }
        for record, embedding in zip(records, embeddings)
    ]
    index.upsert(
        vectors=vectors_to_upsert,
        namespace=settings.PINECONE_NAMESPACE,
    )


def sync_with_pinecone(data: pd.DataFrame, index, embed_model) -> None:
    """Upsert new or modified FAQ records to Pinecone using content hashes."""
    if data.empty:
        logger.info("Tidak ada data FAQ untuk diproses.")
        return

    total_batches = (len(data) + BATCH_SIZE - 1) // BATCH_SIZE

    for start in tqdm(
        range(0, len(data), BATCH_SIZE),
        total=total_batches,
        desc="Sinkronisasi FAQ",
        unit="batch",
    ):
        batch = data.iloc[start:start + BATCH_SIZE]
        records = [_build_faq_record(row) for _, row in batch.iterrows()]
        changed_records, skipped = _filter_changed_records(records, index)
        _upsert_records(changed_records, index, embed_model)

        logger.info(
            "Batch %d: %d di-embed/upsert, %d dilewati karena tidak berubah.",
            start // BATCH_SIZE + 1,
            len(changed_records),
            skipped,
        )


def main() -> None:
    """Load dataset and synchronize FAQ embeddings with Pinecone."""
    configure_logging(settings.LOG_LEVEL)
    data = load_dataset()
    logger.info("Total FAQ dari dataset: %d", len(data))

    index = ensure_pinecone_index()
    embed_model = create_embedding_model()
    sync_with_pinecone(data, index=index, embed_model=embed_model)

    logger.info("Sinkronisasi selesai.")


if __name__ == "__main__":
    main()
