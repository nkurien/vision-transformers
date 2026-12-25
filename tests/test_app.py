"""Unit tests for the pure-NumPy inference service and FastAPI endpoints."""

import base64
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from app.inference import DogBreedPredictor, format_breed_name, preprocess_pil
from vit import VisionTransformer


def _make_jpeg_bytes(w: int = 40, h: int = 30, color=(120, 180, 90)) -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _tiny_predictor() -> DogBreedPredictor:
    classes = [
        "n02085620-Chihuahua",
        "n02099601-golden_retriever",
        "n02110958-pug",
        "n02106662-German_shepherd",
    ]
    model = VisionTransformer(
        img_size=32, patch_size=8, embed_dim=16,
        num_layers=2, num_heads=2, mlp_dim=32,
        num_classes=len(classes), dropout=0.0,
    )
    return DogBreedPredictor(model=model, class_names=classes, img_size=32)


# ---------------------------------------------------------------------------
# Pure-NumPy predictor tests (zero FastAPI dependency required)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("n02085620-Chihuahua",       "Chihuahua"),
    ("n02099601-golden_retriever", "Golden Retriever"),
    ("n02086240-Shih-Tzu",         "Shih-Tzu"),
])
def test_format_breed_name(raw, expected):
    assert format_breed_name(raw) == expected


def test_preprocess_pil_shape_and_range():
    # Arrange
    img = Image.new("RGB", (60, 40), color=(255, 0, 128))

    # Act
    arr = preprocess_pil(img, img_size=32, crop_pct=0.9)

    # Assert
    assert arr.shape == (3, 32, 32)
    assert arr.dtype == np.float32
    assert arr.min() >= -1.0 - 1e-5
    assert arr.max() <=  1.0 + 1e-5


def test_predictor_returns_ranked_probs_and_valid_pngs():
    # Arrange
    pred = _tiny_predictor()
    img_bytes = _make_jpeg_bytes()

    # Act
    out = pred.predict(img_bytes, top_k=3)

    # Assert — top-3 sorted descending, valid probabilities, valid base64 PNGs
    assert len(out["predictions"]) == 3
    probs = [p["probability"] for p in out["predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert out["inference_ms"] >= 0.0

    for key in ("cropped_image_png", "attention_overlay_png"):
        decoded = base64.b64decode(out[key])
        im = Image.open(io.BytesIO(decoded))
        assert im.size == (32, 32)


def test_predictor_rejects_non_image_bytes():
    # Arrange
    pred = _tiny_predictor()

    # Act / Assert
    with pytest.raises(ValueError, match="not a valid image"):
        pred.predict(b"not an image at all")


# ---------------------------------------------------------------------------
# FastAPI endpoint tests
# ---------------------------------------------------------------------------

def test_fastapi_endpoints_health_index_and_predict():
    fastapi = pytest.importorskip("fastapi")
    _ = fastapi
    from fastapi.testclient import TestClient
    from app.main import create_app

    # Arrange
    client = TestClient(create_app(predictor=_tiny_predictor()))

    # Act / Assert — /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "model_loaded": True, "num_classes": 4}

    # Act / Assert — / serves HTML upload page
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.headers["content-type"]
    assert "Dog Breed Classifier" in r_index.text

    # Act / Assert — /predict with valid JPEG
    r_pred = client.post(
        "/predict?top_k=2",
        files={"file": ("dog.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert len(body["predictions"]) == 2
    assert "attention_overlay_png" in body

    # Act / Assert — /predict with invalid bytes returns 400
    r_bad = client.post(
        "/predict",
        files={"file": ("bad.txt", b"hello world", "text/plain")},
    )
    assert r_bad.status_code == 400
