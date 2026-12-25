"""Pure-NumPy Vision Transformer inference service for Stanford Dogs."""

from __future__ import annotations

import base64
import gc
import io
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np
import yaml
from PIL import Image, ImageOps

# Ensure repo src/ is importable whether run from repo root or app/
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from train import load_weights  # noqa: E402
from vit import VisionTransformer  # noqa: E402
from visualize import (  # noqa: E402
    attention_rollout,
    get_attention_maps,
    tensor_to_image,
    upsample_attention_map,
)

# 8-stop inferno colormap LUT (0..1 → RGB in [0, 1]) — avoids matplotlib dependency in Docker
_INFERNO_STOPS = np.array([
    [0.001, 0.000, 0.014],
    [0.129, 0.047, 0.290],
    [0.341, 0.063, 0.429],
    [0.541, 0.133, 0.416],
    [0.735, 0.216, 0.330],
    [0.898, 0.361, 0.188],
    [0.980, 0.645, 0.039],
    [0.988, 0.998, 0.645],
], dtype=np.float32)
_INFERNO_X = np.linspace(0.0, 1.0, len(_INFERNO_STOPS), dtype=np.float32)


def format_breed_name(raw_label: str) -> str:
    """Convert 'n02099601-golden_retriever' → 'Golden Retriever'."""
    name = raw_label.split("-", 1)[-1]
    return name.replace("_", " ").title()


def preprocess_pil(
    img: Image.Image,
    img_size: int = 224,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    crop_pct: float = 0.9,
) -> np.ndarray:
    """Apply exact timm ViT preprocessing (EXIF transpose, bicubic resize, center crop, normalise)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size

    resize_size = max(int(math.floor(img_size / crop_pct)), img_size) if crop_pct < 1.0 else img_size
    if w <= h:
        new_w = resize_size
        new_h = max(int(resize_size * h / w), img_size)
    else:
        new_h = resize_size
        new_w = max(int(resize_size * w / h), img_size)

    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = int(round((new_w - img_size) / 2.0))
    top = int(round((new_h - img_size) / 2.0))
    img = img.crop((left, top, left + img_size, top + img_size))

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - mean_arr) / std_arr
    return x.transpose(2, 0, 1)


def _apply_inferno(gray: np.ndarray) -> np.ndarray:
    """Map (H, W) float array in [0, 1] → (H, W, 3) float32 RGB using inferno colormap."""
    g = np.clip(gray, 0.0, 1.0)
    rgb = np.empty((*g.shape, 3), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = np.interp(g, _INFERNO_X, _INFERNO_STOPS[:, c])
    return rgb


def _encode_rgb_png(img_float: np.ndarray) -> str:
    """Encode (H, W, 3) float image in [0, 1] as base64 PNG string."""
    uint8 = np.clip(img_float * 255.0, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(uint8, mode="RGB").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_attention_overlay_b64(
    image_rgb: np.ndarray,
    rollout_grid: np.ndarray,
    alpha: float = 0.5,
) -> str:
    """Blend an upsampled inferno attention heatmap onto an RGB image and return base64 PNG."""
    H = image_rgb.shape[0]
    heatmap = upsample_attention_map(rollout_grid, H)
    hmax = float(heatmap.max())
    if hmax > 1e-8:
        heatmap = heatmap / hmax
    colored = _apply_inferno(heatmap)
    blended = (1.0 - alpha) * image_rgb + alpha * colored
    return _encode_rgb_png(blended)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exp_s = np.exp(shifted)
    return exp_s / exp_s.sum()


def _ensure_weights_file(model_path: str, model_url: str | None) -> tuple[str, bool]:
    """Return (local_path, downloaded_flag), streaming from model_url if missing."""
    if os.path.isfile(model_path):
        return model_path, False
    if not model_url:
        raise FileNotFoundError(
            f"Model weights not found at '{model_path}'. "
            "Set MODEL_PATH to a local .npy checkpoint or MODEL_URL to download on startup."
        )
    parent = os.path.dirname(model_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = model_path + ".downloading"
    req = urllib.request.Request(
        model_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; vit-dog-breeds/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, model_path)
    return model_path, True


class DogBreedPredictor:
    """Wraps our pure-NumPy VisionTransformer for single-image dog breed inference."""

    def __init__(
        self,
        model: VisionTransformer,
        class_names: list[str],
        img_size: int = 224,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        crop_pct: float = 0.9,
        low_confidence_threshold: float = 0.35,
    ):
        self.model = model
        self.class_names = list(class_names)
        self.img_size = img_size
        self.mean = tuple(mean)
        self.std = tuple(std)
        self.crop_pct = float(crop_pct)
        self.low_confidence_threshold = low_confidence_threshold

    @classmethod
    def from_env(cls) -> "DogBreedPredictor":
        """Build predictor from environment variables (defaults point to repo configs/weights)."""
        config_path = os.environ.get(
            "CONFIG_PATH", os.path.join(_REPO_ROOT, "configs/vit_base.yaml")
        )
        breeds_path = os.environ.get(
            "BREEDS_PATH", os.path.join(_REPO_ROOT, "configs/dog_breeds.json")
        )
        model_path = os.environ.get(
            "MODEL_PATH", os.path.join(_REPO_ROOT, "weights/dogs_checkpoint_best.npy")
        )
        model_url = os.environ.get("MODEL_URL")

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        with open(breeds_path) as f:
            class_names = json.load(f)

        mcfg = cfg["model"]
        pcfg = cfg.get("preprocessing", {})

        model = VisionTransformer(
            img_size=mcfg["img_size"],
            patch_size=mcfg["patch_size"],
            embed_dim=mcfg["embed_dim"],
            num_layers=mcfg["num_layers"],
            num_heads=mcfg["num_heads"],
            mlp_dim=mcfg["mlp_dim"],
            num_classes=len(class_names),
            dropout=0.0,
        )

        weights_file, downloaded = _ensure_weights_file(model_path, model_url)
        try:
            load_weights(model, weights_file, skip_head=False)
        finally:
            # On Cloud Run, /tmp is in-memory tmpfs — remove downloaded copy to free ~164 MB RAM
            if downloaded and os.path.exists(weights_file):
                os.remove(weights_file)
            gc.collect()

        return cls(
            model=model,
            class_names=class_names,
            img_size=mcfg["img_size"],
            mean=tuple(pcfg.get("mean", (0.5, 0.5, 0.5))),
            std=tuple(pcfg.get("std", (0.5, 0.5, 0.5))),
            crop_pct=float(pcfg.get("crop_pct", 0.9)),
        )

    def predict(self, image_bytes: bytes, top_k: int = 5) -> dict:
        """Classify uploaded image bytes and return Top-K breeds + attention rollout PNG."""
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img.load()
        except Exception as exc:
            raise ValueError("Uploaded file is not a valid image.") from exc

        t0 = time.perf_counter()
        x = preprocess_pil(
            pil_img,
            img_size=self.img_size,
            mean=self.mean,
            std=self.std,
            crop_pct=self.crop_pct,
        )
        logits, attn_layers = get_attention_maps(self.model, x[np.newaxis])
        probs = _softmax_1d(logits[0].astype(np.float64))
        rollout = attention_rollout(
            attn_layers, head_fusion="mean", discard_ratio=0.5, normalize=True
        )[0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        k = min(top_k, len(self.class_names))
        top_indices = np.argsort(probs)[::-1][:k]
        predictions = [
            {
                "breed": format_breed_name(self.class_names[int(i)]),
                "raw_label": self.class_names[int(i)],
                "probability": float(probs[int(i)]),
            }
            for i in top_indices
        ]

        img_rgb = tensor_to_image(x, mean=self.mean, std=self.std)
        top1_prob = predictions[0]["probability"]

        return {
            "predictions": predictions,
            "top1_confidence": top1_prob,
            "low_confidence": top1_prob < self.low_confidence_threshold,
            "inference_ms": round(inference_ms, 1),
            "cropped_image_png": _encode_rgb_png(img_rgb),
            "attention_overlay_png": render_attention_overlay_b64(img_rgb, rollout),
        }
