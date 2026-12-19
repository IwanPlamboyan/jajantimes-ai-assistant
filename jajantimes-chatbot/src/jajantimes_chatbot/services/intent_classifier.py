from functools import lru_cache
from pathlib import Path
import re
import sys

import joblib

MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "intent_model.joblib"
)


def clean(text: str) -> str:
    """Normalize input text identically to the intent model training preprocessor."""
    normalized = text.lower()
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


@lru_cache(maxsize=1)
def load_intent_model():
    """Load and cache the serialized intent classification pipeline."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model intent tidak ditemukan: {MODEL_PATH}"
        )

    # The model was pickled from a notebook/script where `clean` lived on `__main__`.
    main_module = sys.modules.get("__main__")
    had_clean = main_module is not None and hasattr(main_module, "clean")
    if main_module is not None and not had_clean:
        setattr(main_module, "clean", clean)

    try:
        return joblib.load(MODEL_PATH)
    finally:
        if main_module is not None and not had_clean and hasattr(main_module, "clean"):
            delattr(main_module, "clean")


def predict_intent(message: str) -> str:
    """Predict the customer intent label for a user message."""
    model = load_intent_model()
    prediction = model.predict([message])[0]
    return str(prediction)
