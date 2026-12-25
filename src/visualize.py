"""Attention visualisation, bounding-box focus analysis, and evaluation plots for ViT.

Implements:
- Attention extraction and Abnar & Zuidema (2020) attention rollout
- Per-head CLS-to-patch attention maps
- Stanford Dogs PASCAL VOC XML bounding-box loading, crop alignment, and attention-in-box mass
- Misclassification filtering, same-breed comparison helpers, confusion matrix & top confused pairs
- Matplotlib plotting utilities (overlays, head grids, breed comparisons, confusion matrices, curves)
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


def _import_matplotlib():
    try:
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting — run `pip install matplotlib`"
        ) from exc
    return plt, patches


# ---------------------------------------------------------------------------
# Attention extraction & rollout
# ---------------------------------------------------------------------------

def get_attention_maps(
    model, x: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run an inference forward pass and collect attention weights from every block.

    Args:
        model: VisionTransformer instance.
        x:     Input images, shape (B, C, H, W).

    Returns:
        logits:      (B, num_classes)
        attn_layers: list of length num_layers; each array has shape (B, num_heads, N, N).
    """
    logits = model.forward(x, training=False)
    attn_layers = [block.cache["attn_weights"] for block in model.encoder.blocks]
    return logits, attn_layers


def _fuse_heads(attn: np.ndarray, head_fusion: str) -> np.ndarray:
    """Fuse multi-head attention (B, h, N, N) → (B, N, N)."""
    if head_fusion == "mean":
        return attn.mean(axis=1)
    if head_fusion == "max":
        return attn.max(axis=1)
    if head_fusion == "min":
        return attn.min(axis=1)
    raise ValueError(f"Unknown head_fusion '{head_fusion}'; expected 'mean', 'max', or 'min'.")


def attention_rollout(
    attn_layers: list[np.ndarray],
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
    start_layer: int = 0,
    normalize: bool = True,
) -> np.ndarray:
    """Compute CLS-to-patch attention rollout across transformer layers (Abnar & Zuidema, 2020).

    At each layer:
        1. Fuse heads via mean / max / min.
        2. Optionally discard the lowest `discard_ratio` fraction of non-CLS weights.
        3. Account for residual connections: A_bar = 0.5 * A + 0.5 * I, row-normalised.
        4. Multiply rollout = A_bar @ rollout from `start_layer` through the final layer.

    Args:
        attn_layers:   List of (B, num_heads, N, N) attention arrays (N = 1 + grid^2).
        head_fusion:   'mean', 'max', or 'min'.
        discard_ratio: Fraction in [0, 1) of lowest non-CLS attention weights to zero out.
        start_layer:   First layer index included in rollout (default 0).
        normalize:     If True, min-max scale each sample's map to [0, 1].
                       If False, return raw probability mass over patches (sums to 1 per image).

    Returns:
        maps: (B, grid, grid) float32 spatial attention rollout maps.
    """
    if not attn_layers:
        raise ValueError("attn_layers must be non-empty.")
    if not (0.0 <= discard_ratio < 1.0):
        raise ValueError(f"discard_ratio must be in [0, 1), got {discard_ratio}.")

    layers = attn_layers[start_layer:]
    if not layers:
        raise ValueError(f"start_layer={start_layer} leaves no layers (total={len(attn_layers)}).")

    B, _, N, _ = layers[0].shape
    num_patches = N - 1
    grid = int(round(math.sqrt(num_patches)))
    if grid * grid != num_patches:
        raise ValueError(f"Expected square patch grid, got {num_patches} patches (N={N}).")

    eye = np.eye(N, dtype=np.float32)[np.newaxis, :, :]
    rollout = np.broadcast_to(eye, (B, N, N)).copy()

    for attn in layers:
        fused = _fuse_heads(attn.astype(np.float32, copy=False), head_fusion)  # (B, N, N)
        if discard_ratio > 0.0:
            fused = fused.copy()
            flat = fused.reshape(B, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                for b in range(B):
                    # Preserve CLS self-attention at index 0
                    order = np.argsort(flat[b])
                    drop = order[order != 0][:k]
                    flat[b, drop] = 0.0
        aug = 0.5 * fused + 0.5 * eye
        aug /= aug.sum(axis=-1, keepdims=True) + 1e-8
        rollout = aug @ rollout

    cls_to_patches = rollout[:, 0, 1:]  # (B, num_patches)
    if normalize:
        mins = cls_to_patches.min(axis=-1, keepdims=True)
        maxs = cls_to_patches.max(axis=-1, keepdims=True)
        cls_to_patches = (cls_to_patches - mins) / (maxs - mins + 1e-8)
    else:
        cls_to_patches = cls_to_patches / (cls_to_patches.sum(axis=-1, keepdims=True) + 1e-8)

    return cls_to_patches.reshape(B, grid, grid).astype(np.float32)


def head_attention_maps(
    attn_layers: list[np.ndarray],
    layer_idx: int = -1,
    normalize: bool = True,
) -> np.ndarray:
    """Extract per-head CLS-to-patch attention maps from a single transformer layer.

    Args:
        attn_layers: List of (B, num_heads, N, N) arrays.
        layer_idx:   Which layer to inspect (default -1, final block).
        normalize:   If True, min-max scale each head's map to [0, 1].

    Returns:
        maps: (B, num_heads, grid, grid) float32.
    """
    attn = attn_layers[layer_idx].astype(np.float32, copy=False)  # (B, h, N, N)
    B, h, N, _ = attn.shape
    num_patches = N - 1
    grid = int(round(math.sqrt(num_patches)))
    if grid * grid != num_patches:
        raise ValueError(f"Expected square patch grid, got {num_patches} patches (N={N}).")

    cls_to_patches = attn[:, :, 0, 1:]  # (B, h, num_patches)
    if normalize:
        mins = cls_to_patches.min(axis=-1, keepdims=True)
        maxs = cls_to_patches.max(axis=-1, keepdims=True)
        cls_to_patches = (cls_to_patches - mins) / (maxs - mins + 1e-8)
    else:
        cls_to_patches = cls_to_patches / (cls_to_patches.sum(axis=-1, keepdims=True) + 1e-8)

    return cls_to_patches.reshape(B, h, grid, grid)


def upsample_attention_map(attn_grid: np.ndarray, img_size: int) -> np.ndarray:
    """Bicubic-upsample a 2D patch-grid attention map (grid, grid) → (img_size, img_size)."""
    pil = Image.fromarray(attn_grid.astype(np.float32), mode="F")
    resized = pil.resize((img_size, img_size), Image.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32)
    return np.clip(arr, 0.0, None)


# ---------------------------------------------------------------------------
# Bounding boxes & attention-focus metric (Stanford Dogs VOC XML)
# ---------------------------------------------------------------------------

def load_dog_bboxes(
    image_path: str,
    annotations_dir: str = "data/archive/annotations/Annotation",
) -> tuple[tuple[int, int], list[tuple[int, int, int, int]]] | None:
    """Load ground-truth PASCAL VOC bounding boxes for a Stanford Dogs image.

    Maps `.../Images/{breed}/{stem}.jpg` → `{annotations_dir}/{breed}/{stem}`.

    Returns:
        ((orig_w, orig_h), [(xmin, ymin, xmax, ymax), ...]) or None if not found.
    """
    breed = os.path.basename(os.path.dirname(image_path))
    stem = os.path.splitext(os.path.basename(image_path))[0]
    xml_path = os.path.join(annotations_dir, breed, stem)
    if not os.path.isfile(xml_path):
        return None

    root = ET.parse(xml_path).getroot()
    size_el = root.find("size")
    if size_el is None:
        return None
    orig_w = int(size_el.findtext("width", "0"))
    orig_h = int(size_el.findtext("height", "0"))

    bboxes = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = int(float(box.findtext("xmin", "0")))
        ymin = int(float(box.findtext("ymin", "0")))
        xmax = int(float(box.findtext("xmax", "0")))
        ymax = int(float(box.findtext("ymax", "0")))
        bboxes.append((xmin, ymin, xmax, ymax))

    return (orig_w, orig_h), bboxes


def transform_bboxes(
    bboxes: list[tuple[int, int, int, int]],
    orig_size: tuple[int, int],
    img_size: int = 224,
    crop_pct: float = 0.9,
) -> list[tuple[float, float, float, float]]:
    """Map original-image bounding boxes through the exact resize + center-crop of _load_image."""
    w, h = orig_size
    if w <= 0 or h <= 0:
        return []

    resize_size = max(int(math.floor(img_size / crop_pct)), img_size) if crop_pct < 1.0 else img_size
    if w <= h:
        new_w = resize_size
        new_h = max(int(resize_size * h / w), img_size)
    else:
        new_h = resize_size
        new_w = max(int(resize_size * w / h), img_size)

    scale_x = new_w / w
    scale_y = new_h / h
    left = int(round((new_w - img_size) / 2.0))
    top = int(round((new_h - img_size) / 2.0))

    transformed = []
    for xmin, ymin, xmax, ymax in bboxes:
        x1 = max(0.0, min(float(img_size), xmin * scale_x - left))
        y1 = max(0.0, min(float(img_size), ymin * scale_y - top))
        x2 = max(0.0, min(float(img_size), xmax * scale_x - left))
        y2 = max(0.0, min(float(img_size), ymax * scale_y - top))
        if x2 > x1 and y2 > y1:
            transformed.append((x1, y1, x2, y2))
    return transformed


def bbox_attention_mass(
    attn_map: np.ndarray,
    bboxes: list[tuple[float, float, float, float]],
) -> float:
    """Fraction of total attention mass falling inside the union of bounding boxes.

    Args:
        attn_map: (H, W) non-negative attention map (already upsampled to image pixels).
        bboxes:   List of (xmin, ymin, xmax, ymax) coordinates in [0, W] × [0, H].

    Returns:
        Float in [0, 1] measuring foreground (dog) vs background focus.
    """
    total = float(np.clip(attn_map, 0.0, None).sum())
    if total <= 0.0 or not bboxes:
        return 0.0

    H, W = attn_map.shape
    mask = np.zeros((H, W), dtype=bool)
    for xmin, ymin, xmax, ymax in bboxes:
        x1 = max(0, min(W, int(math.floor(xmin))))
        y1 = max(0, min(H, int(math.floor(ymin))))
        x2 = max(0, min(W, int(math.ceil(xmax))))
        y2 = max(0, min(H, int(math.ceil(ymax))))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True

    inside = float(np.clip(attn_map, 0.0, None)[mask].sum())
    return inside / total


# ---------------------------------------------------------------------------
# Prediction analysis & confusion matrix
# ---------------------------------------------------------------------------

def find_misclassifications(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return 1D array of indices where pred != true."""
    return np.flatnonzero(np.asarray(preds) != np.asarray(targets))


def find_breed_comparison(
    preds: np.ndarray, targets: np.ndarray, class_idx: int
) -> tuple[int, int] | None:
    """Find a (correct_idx, wrong_idx) pair for the same ground-truth breed, or None."""
    preds = np.asarray(preds)
    targets = np.asarray(targets)
    correct = np.flatnonzero((targets == class_idx) & (preds == class_idx))
    wrong = np.flatnonzero((targets == class_idx) & (preds != class_idx))
    if len(correct) == 0 or len(wrong) == 0:
        return None
    return int(correct[0]), int(wrong[0])


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    """Compute (num_classes, num_classes) confusion matrix (rows=true, cols=pred)."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


def top_confused_pairs(
    cm: np.ndarray,
    class_names: list[str] | None = None,
    top_k: int = 10,
) -> list[tuple[int, str | int, str | int]]:
    """Return the top-k off-diagonal (count, true_label, pred_label) error pairs."""
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    flat_idx = np.argsort(off_diag.ravel())[::-1]
    C = cm.shape[0]
    results = []
    for idx in flat_idx:
        count = int(off_diag.ravel()[idx])
        if count <= 0 or len(results) >= top_k:
            break
        r, c = divmod(int(idx), C)
        t_lbl = class_names[r] if class_names is not None else r
        p_lbl = class_names[c] if class_names is not None else c
        results.append((count, t_lbl, p_lbl))
    return results


def per_class_accuracy(
    cm: np.ndarray, class_names: list[str] | None = None
) -> list[tuple[float, int, str | int]]:
    """Return [(accuracy, support, label), ...] sorted from lowest to highest accuracy."""
    rows = []
    for i in range(cm.shape[0]):
        support = int(cm[i].sum())
        acc = float(cm[i, i]) / support if support > 0 else 0.0
        lbl = class_names[i] if class_names is not None else i
        rows.append((acc, support, lbl))
    rows.sort(key=lambda r: (r[0], -r[1]))
    return rows


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def tensor_to_image(
    x: np.ndarray,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """Convert normalised (C, H, W) tensor back to displayable (H, W, 3) float32 in [0, 1]."""
    if x.ndim == 3 and x.shape[0] == 1:
        img = (x[0] * 0.5 + 0.5)
        img = np.stack([img, img, img], axis=-1)
    else:
        mean_arr = np.asarray(mean, dtype=np.float32)[:, None, None]
        std_arr = np.asarray(std, dtype=np.float32)[:, None, None]
        img = (x * std_arr + mean_arr).transpose(1, 2, 0)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _draw_bboxes(ax, bboxes: list[tuple[float, float, float, float]] | None) -> None:
    if not bboxes:
        return
    _, patches = _import_matplotlib()
    for xmin, ymin, xmax, ymax in bboxes:
        rect = patches.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            linewidth=2.0, edgecolor="lime", facecolor="none",
        )
        ax.add_patch(rect)


def _maybe_save(fig, save_path: str | None) -> None:
    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_attention_overlay(
    image: np.ndarray,
    attn_map: np.ndarray,
    bboxes: list[tuple[float, float, float, float]] | None = None,
    title: str | None = None,
    alpha: float = 0.5,
    cmap: str = "inferno",
    ax=None,
    save_path: str | None = None,
):
    """Overlay an attention heatmap (and optional ground-truth bboxes) onto an RGB image."""
    plt, _ = _import_matplotlib()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.figure

    H = image.shape[0]
    heatmap = attn_map if attn_map.shape[0] == H else upsample_attention_map(attn_map, H)
    ax.imshow(image)
    ax.imshow(heatmap, cmap=cmap, alpha=alpha, vmin=0.0, vmax=max(float(heatmap.max()), 1e-8))
    _draw_bboxes(ax, bboxes)
    if title:
        ax.set_title(title, fontsize=10)
    ax.axis("off")

    if created_fig:
        fig.tight_layout()
        _maybe_save(fig, save_path)
    return fig


def plot_head_attention(
    image: np.ndarray,
    head_maps: np.ndarray,
    bboxes: list[tuple[float, float, float, float]] | None = None,
    title: str | None = None,
    alpha: float = 0.55,
    save_path: str | None = None,
):
    """Plot the original image alongside each individual attention head's CLS focus map.

    Args:
        image:     (H, W, 3) float image in [0, 1].
        head_maps: (num_heads, grid, grid) attention maps for a single image.
    """
    plt, _ = _import_matplotlib()
    num_heads = head_maps.shape[0]
    n_panels = num_heads + 1
    cols = min(5, n_panels)
    rows = math.ceil(n_panels / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    axes_flat[0].imshow(image)
    _draw_bboxes(axes_flat[0], bboxes)
    axes_flat[0].set_title("Original", fontsize=10)
    axes_flat[0].axis("off")

    H = image.shape[0]
    for h in range(num_heads):
        ax = axes_flat[h + 1]
        hm = upsample_attention_map(head_maps[h], H)
        lbl = f"Head {h}"
        if bboxes:
            lbl += f" (box {bbox_attention_mass(hm, bboxes):.0%})"
        plot_attention_overlay(image, hm, bboxes=bboxes, title=lbl, alpha=alpha, ax=ax)

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_breed_comparison(
    correct_img: np.ndarray,
    correct_map: np.ndarray,
    wrong_img: np.ndarray,
    wrong_map: np.ndarray,
    true_breed: str,
    pred_breed: str,
    correct_bboxes: list[tuple[float, float, float, float]] | None = None,
    wrong_bboxes: list[tuple[float, float, float, float]] | None = None,
    save_path: str | None = None,
):
    """Side-by-side case study: same breed, correct prediction vs. misclassified prediction."""
    plt, _ = _import_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5))

    H_c, H_w = correct_img.shape[0], wrong_img.shape[0]
    hm_c = correct_map if correct_map.shape[0] == H_c else upsample_attention_map(correct_map, H_c)
    hm_w = wrong_map if wrong_map.shape[0] == H_w else upsample_attention_map(wrong_map, H_w)

    axes[0, 0].imshow(correct_img)
    _draw_bboxes(axes[0, 0], correct_bboxes)
    axes[0, 0].set_title(f"Correct: {true_breed}", fontsize=10)
    axes[0, 0].axis("off")

    c_title = "Attention Rollout (Correct)"
    if correct_bboxes:
        c_title += f" — {bbox_attention_mass(hm_c, correct_bboxes):.0%} in box"
    plot_attention_overlay(correct_img, hm_c, bboxes=correct_bboxes, title=c_title, ax=axes[0, 1])

    axes[1, 0].imshow(wrong_img)
    _draw_bboxes(axes[1, 0], wrong_bboxes)
    axes[1, 0].set_title(f"Wrong: true={true_breed}\npred={pred_breed}", fontsize=10)
    axes[1, 0].axis("off")

    w_title = "Attention Rollout (Misclassified)"
    if wrong_bboxes:
        w_title += f" — {bbox_attention_mass(hm_w, wrong_bboxes):.0%} in box"
    plot_attention_overlay(wrong_img, hm_w, bboxes=wrong_bboxes, title=w_title, ax=axes[1, 1])

    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str] | None = None,
    top_n_confused: int | None = None,
    title: str = "Confusion Matrix",
    save_path: str | None = None,
):
    """Plot full confusion matrix, or sub-matrix of the `top_n_confused` most-errored classes."""
    plt, _ = _import_matplotlib()
    if top_n_confused is not None and top_n_confused < cm.shape[0]:
        errors = cm.sum(axis=1) - np.diag(cm)
        idx = np.argsort(errors)[::-1][:top_n_confused]
        cm_plot = cm[np.ix_(idx, idx)]
        labels = [class_names[i] for i in idx] if class_names is not None else [str(i) for i in idx]
    else:
        cm_plot = cm
        labels = list(class_names) if class_names is not None else [str(i) for i in range(cm.shape[0])]

    n = cm_plot.shape[0]
    fig_size = max(6.0, min(14.0, n * 0.65))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    if n <= 25:
        short_labels = [lbl.split("-", 1)[-1] if "-" in lbl else lbl for lbl in labels]
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(short_labels, fontsize=8)
        thresh = cm_plot.max() / 2.0 if cm_plot.size else 0
        for r in range(n):
            for c in range(n):
                val = int(cm_plot[r, c])
                if val > 0:
                    ax.text(
                        c, r, str(val), ha="center", va="center", fontsize=7,
                        color="white" if val > thresh else "black",
                    )

    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_training_curves(
    history: dict,
    title: str = "Training History",
    save_path: str | None = None,
):
    """Plot train/val loss and accuracy curves across epochs."""
    plt, _ = _import_matplotlib()
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Top-1 Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
