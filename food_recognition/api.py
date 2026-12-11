"""HTTP prediction API for a trained food classifier."""

import io
import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from security import integrity

from .model import load_checkpoint, predict

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_TYPES = {"image/jpeg", "image/png", "image/webp"}
# Origins of the local web UI (see web/README.md). Override with a comma-separated
# FOOD_CORS_ORIGINS list; no production origin is hard-coded.
# FastAPI/Starlette version note: keep starlette>=0.27,<1 to avoid on_startup TypeError
DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
app = FastAPI(title="Food Recognition API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("FOOD_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_model():
    path = os.environ.get("FOOD_MODEL_PATH", "artifacts/food_model.pt")
    # If a trusted hash file sits next to the model, refuse a model that was changed.
    if integrity.hash_file_for(path).exists() and not integrity.verify(path):
        raise ValueError("Model file does not match its trusted SHA-256 hash")
    return load_checkpoint(path)


@app.get("/health")
def health():
    try:
        get_model()
    except (OSError, ValueError, KeyError, RuntimeError):
        return {"status": "model_unavailable"}
    return {"status": "ready"}


@app.post("/predict")
async def predict_image(file: UploadFile):
    if file.content_type not in SUPPORTED_TYPES:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image")
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB")
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "Invalid image file") from None
    try:
        model, classes = get_model()
    except (OSError, ValueError, KeyError, RuntimeError):
        raise HTTPException(503, "Model checkpoint is unavailable") from None
    return {"predictions": predict(model, classes, image)}
