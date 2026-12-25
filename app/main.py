"""FastAPI web service for the pure-NumPy Stanford Dogs Vision Transformer."""

from __future__ import annotations

import logging
import os
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.inference import DogBreedPredictor

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
_STATIC_INDEX = os.path.join(os.path.dirname(__file__), "static", "index.html")


def create_app(predictor: DogBreedPredictor | None = None) -> FastAPI:
    app = FastAPI(
        title="Vision Transformer (Pure NumPy) — Dog Breed Classifier",
        version="1.0.0",
    )

    raw_origins = os.environ.get("ALLOW_ORIGINS", "*").strip()
    origins = ["*"] if raw_origins == "*" else [o.strip() for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    state: dict[str, DogBreedPredictor | None] = {"predictor": predictor}
    load_lock = Lock()

    def _get_predictor() -> DogBreedPredictor:
        if state["predictor"] is None:
            with load_lock:
                if state["predictor"] is None:
                    state["predictor"] = DogBreedPredictor.from_env()
        return state["predictor"]

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(_STATIC_INDEX, media_type="text/html")

    @app.get("/health")
    def health():
        pred = state["predictor"]
        return {
            "status": "ok",
            "model_loaded": pred is not None,
            "num_classes": len(pred.class_names) if pred is not None else 120,
        }

    @app.post("/predict")
    async def predict(file: UploadFile = File(...), top_k: int = 5):
        if top_k < 1 or top_k > 20:
            raise HTTPException(status_code=400, detail="top_k must be between 1 and 20.")

        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Empty upload.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

        try:
            pred = _get_predictor()
        except Exception as exc:
            logger.exception("Failed to load model")
            raise HTTPException(
                status_code=503,
                detail=f"Model load failed ({type(exc).__name__}): {exc}",
            ) from exc

        try:
            return pred.predict(data, top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Inference failed")
            raise HTTPException(
                status_code=500,
                detail=f"Inference failed ({type(exc).__name__}): {exc}",
            ) from exc

    return app


app = create_app()
