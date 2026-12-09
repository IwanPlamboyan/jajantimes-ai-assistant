"""
API rekomendasi produk kasir JajanTimes.

POST /recommend -> rekomendasi produk + kalimat tawaran untuk kasir
GET  /products   -> daftar seluruh produk dalam vocabulary model
GET  /health     -> status layanan

Jalankan dari folder yang berisi app.py dan folder artifacts:
    uvicorn app:app --reload

Model ini menggunakan representasi keranjang produk (multi-hot) saja.
Kolom `period` dan `customer_type` tidak digunakan.
"""
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = Path(os.getenv("ARTIFACT_DIR", str(BASE_DIR / "artifacts")))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "8000"))
DEVICE = torch.device("cpu")


def normalize_item(name: str) -> str:
    """Samakan format nama produk untuk pencocokan vocabulary."""
    return re.sub(r"\s+", " ", name.strip().lower().replace("_", " "))


# ---------------------------------------------------------------- model
class DenoisingAE(nn.Module):
    """Arsitektur harus cocok dengan model yang disimpan notebook tanpa konteks."""

    def __init__(self, vocab_size: int, hidden: int, latent: int, p_in: float, p: float):
        super().__init__()
        self.drop = nn.Dropout(p_in)
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, latent),
            nn.ReLU(),
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, vocab_size),
        )

    def forward(self, x):
        return self.net(self.drop(x))


class Recommender:
    def __init__(self, art_dir: Path):
        meta_path = art_dir / "meta.json"
        model_path = art_dir / "mlp.pt"
        if not meta_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                f"Artefak model tidak lengkap. Pastikan {meta_path} dan {model_path} tersedia."
            )

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.vocab: List[str] = self.meta["vocab"]
        self.k: int = int(self.meta.get("k", 3))
        self.item2idx = {normalize_item(name): i for i, name in enumerate(self.vocab)}
        arch = self.meta["arch"]

        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
        self.nets = []
        for state in checkpoint["states"]:
            net = DenoisingAE(
                len(self.vocab),
                int(arch["hidden"]),
                int(arch["latent"]),
                float(arch["p_in"]),
                float(arch["p"]),
            ).to(DEVICE)
            net.load_state_dict(state)
            net.eval()
            self.nets.append(net)

        if not self.nets:
            raise ValueError("Artefak mlp.pt tidak berisi model ensemble.")

    @torch.no_grad()
    def recommend(self, cart: List[str]):
        known, ignored = [], []
        for raw in cart:
            key = normalize_item(raw)
            if key in self.item2idx:
                # Gunakan ejaan nama produk yang konsisten dengan vocabulary.
                known.append(self.vocab[self.item2idx[key]])
            else:
                ignored.append(raw)

        if not known:
            raise ValueError(
                "Tidak ada produk di keranjang yang dikenali model. "
                f"Produk yang dikenal: {self.vocab}"
            )

        x = np.zeros((1, len(self.vocab)), dtype=np.float32)
        for name in known:
            x[0, self.item2idx[normalize_item(name)]] = 1.0
        xt = torch.from_numpy(x).to(DEVICE)

        scores = np.mean(
            [torch.sigmoid(net(xt))[0].cpu().numpy() for net in self.nets],
            axis=0,
        ).astype(np.float64)

        # Jangan merekomendasikan produk yang sudah ada di keranjang.
        scores[x[0] > 0] = -np.inf
        ranked = [int(i) for i in np.argsort(-scores) if np.isfinite(scores[i])]
        recs = [(self.vocab[i], float(scores[i])) for i in ranked[: self.k]]
        return recs, known, ignored


# ---------------------------------------------------------------- kalimat tawaran
def template_offer(cart: List[str], recs: List[str]) -> str:
    if not recs:
        return "Terima kasih, Kak! Ada tambahan lain yang mau dibeli?"
    sentence = f"Kak, mau tambah {recs[0]} juga?"
    if len(recs) > 1 and cart:
        sentence += f" Bisa juga {' atau '.join(recs[1:])}, cocok dipasangkan dengan {cart[-1]}."
    return sentence


def generate_offer(cart: List[str], recs: List[str]):
    """Gunakan Gemini bila tersedia; jika gagal, gunakan template lokal."""
    key = os.getenv("GEMINI_API_KEY")
    if not key or not recs:
        return template_offer(cart, recs), "template"

    prompt = (
        "Kamu asisten kasir toko jajanan yang ramah. Tulis SATU kalimat tawaran singkat "
        "(maksimal 25 kata, Bahasa Indonesia santai, sapaan 'Kak') agar pelanggan menambah produk.\n"
        f"Yang sudah dibeli: {', '.join(cart)}\n"
        f"Produk yang ditawarkan (urut prioritas): {', '.join(recs)}\n"
        "Aturan: hanya sebut produk yang ditawarkan, jangan mengarang promo, diskon, atau harga, tanpa emoji."
    )
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
        generated = (
            client.models.generate_content(model=GEMINI_MODEL, contents=prompt).text or ""
        ).strip()
        valid = (
            0 < len(generated) <= 220
            and "\n" not in generated
            and recs[0].lower() in generated.lower()
            and not re.search(r"\d", generated)
        )
        if valid:
            return generated, "gemini"
    except Exception as exc:  # noqa: BLE001
        print(f"[Gemini gagal -> template] {type(exc).__name__}: {str(exc)[:120]}")

    return template_offer(cart, recs), "template"


# ---------------------------------------------------------------- API
class RecommendRequest(BaseModel):
    cart: List[str] = Field(
        ...,
        min_length=1,
        description="Nama produk yang sudah ada di keranjang.",
        examples=[["brownies kecil"]],
    )
    use_genai: bool = Field(
        True,
        description="False berarti memakai kalimat template tanpa memanggil Gemini.",
    )


class Rec(BaseModel):
    rank: int
    product: str
    score: float = Field(..., description="Skor relatif model, bukan probabilitas terkalibrasi.")


class RecommendResponse(BaseModel):
    cart: List[str]
    recommendations: List[Rec]
    offer: str
    offer_source: Literal["gemini", "template"]
    ignored_items: List[str] = Field(
        default_factory=list,
        description="Produk di keranjang yang tidak dikenal model.",
    )
    model: str = "MLP denoising autoencoder tanpa konteks (ensemble seed)"


state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["rec"] = Recommender(ART_DIR)
    yield
    state.clear()


app = FastAPI(
    title="JajanTimes - Rekomendasi Produk Kasir",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/")
def frontend():
    index_path = BASE_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "JajanTimes recommendation API", "docs": "/docs"}


@app.get("/health")
def health():
    r: Recommender = state["rec"]
    return {
        "status": "ok",
        "n_products": len(r.vocab),
        "model": r.meta.get("model", "MLP denoising autoencoder tanpa konteks"),
        "features": ["cart"],
        "genai": "gemini" if os.getenv("GEMINI_API_KEY") else "template-only",
    }


@app.get("/products")
def products():
    r: Recommender = state["rec"]
    return {"products": r.vocab}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    r: Recommender = state["rec"]
    try:
        recs, known, ignored = r.recommend(req.cart)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    names = [product for product, _ in recs]
    if req.use_genai:
        offer, source = generate_offer(known, names)
    else:
        offer, source = template_offer(known, names), "template"

    return RecommendResponse(
        cart=known,
        recommendations=[
            Rec(rank=i + 1, product=product, score=round(score, 4))
            for i, (product, score) in enumerate(recs)
        ],
        offer=offer,
        offer_source=source,
        ignored_items=ignored,
        model=r.meta.get("model", "MLP denoising autoencoder tanpa konteks (ensemble seed)"),
    )
