"""Unit tests for attention rollout, head maps, bounding-box alignment, and plotting helpers."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vit import VisionTransformer
from visualize import (
    attention_rollout,
    bbox_attention_mass,
    confusion_matrix,
    find_breed_comparison,
    find_misclassifications,
    get_attention_maps,
    head_attention_maps,
    load_dog_bboxes,
    per_class_accuracy,
    plot_attention_overlay,
    plot_breed_comparison,
    plot_confusion_matrix,
    plot_head_attention,
    plot_training_curves,
    tensor_to_image,
    top_confused_pairs,
    transform_bboxes,
    upsample_attention_map,
)


def _tiny_vit(num_layers: int = 3, num_heads: int = 2) -> VisionTransformer:
    return VisionTransformer(
        img_size=32, patch_size=8, in_channels=3,
        embed_dim=16, num_layers=num_layers, num_heads=num_heads,
        mlp_dim=32, num_classes=4, dropout=0.0,
    )


# ---------------------------------------------------------------------------
# Attention extraction & rollout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("head_fusion", ["mean", "max", "min"])
@pytest.mark.parametrize("discard_ratio", [0.0, 0.5])
def test_attention_rollout_shape_and_range(head_fusion, discard_ratio):
    # Arrange — 32x32 with patch_size=8 → 4x4 grid (16 patches + 1 CLS = 17 tokens)
    rng = np.random.default_rng(0)
    model = _tiny_vit(num_layers=3, num_heads=2)
    x = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)

    # Act
    logits, attn_layers = get_attention_maps(model, x)
    maps = attention_rollout(attn_layers, head_fusion=head_fusion, discard_ratio=discard_ratio)

    # Assert
    assert logits.shape == (2, 4)
    assert len(attn_layers) == 3
    assert maps.shape == (2, 4, 4)
    assert maps.dtype == np.float32
    assert maps.min() >= 0.0 - 1e-6
    assert maps.max() <= 1.0 + 1e-6


def test_attention_rollout_unnormalised_sums_to_one():
    # Arrange
    rng = np.random.default_rng(1)
    model = _tiny_vit(num_layers=2, num_heads=4)
    x = rng.standard_normal((3, 3, 32, 32)).astype(np.float32)
    _, attn_layers = get_attention_maps(model, x)

    # Act
    maps = attention_rollout(attn_layers, normalize=False)

    # Assert — each image's spatial attention mass sums to 1
    np.testing.assert_allclose(maps.sum(axis=(1, 2)), np.ones(3), atol=1e-5)


def test_attention_rollout_tracks_known_hot_patch():
    """If every layer directs CLS attention exclusively to patch k, rollout must peak at patch k."""
    # Arrange — 2x2 grid (N=5: CLS + 4 patches), patch index 2 (row 1, col 0) gets all CLS weight
    B, h, N = 1, 2, 5
    A = np.zeros((B, h, N, N), dtype=np.float32)
    A[:, :, 0, 3] = 1.0          # CLS → patch 2 (token index 3)
    for t in range(1, N):
        A[:, :, t, t] = 1.0      # patches attend to themselves

    # Act
    maps = attention_rollout([A, A], normalize=True)

    # Assert — peak is at grid[1, 0] (patch index 2)
    assert maps.shape == (1, 2, 2)
    assert np.unravel_index(np.argmax(maps[0]), (2, 2)) == (1, 0)
    assert maps[0, 1, 0] > 0.99


def test_head_attention_maps_and_upsample():
    # Arrange
    rng = np.random.default_rng(2)
    model = _tiny_vit(num_layers=2, num_heads=4)
    x = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)
    _, attn_layers = get_attention_maps(model, x)

    # Act
    head_maps = head_attention_maps(attn_layers, layer_idx=-1)
    up = upsample_attention_map(head_maps[0, 0], img_size=32)

    # Assert
    assert head_maps.shape == (2, 4, 4, 4)
    assert up.shape == (32, 32)
    assert up.min() >= 0.0


# ---------------------------------------------------------------------------
# Bounding boxes & attention mass
# ---------------------------------------------------------------------------

def test_load_dog_bboxes_parses_voc_xml(tmp_path):
    # Arrange
    ann_dir = tmp_path / "Annotation" / "n02085620-Chihuahua"
    ann_dir.mkdir(parents=True)
    xml = """<annotation>
        <size><width>333</width><height>500</height><depth>3</depth></size>
        <object><bndbox><xmin>25</xmin><ymin>10</ymin><xmax>276</xmax><ymax>498</ymax></bndbox></object>
    </annotation>"""
    (ann_dir / "img_1").write_text(xml)
    img_path = str(tmp_path / "Images" / "n02085620-Chihuahua" / "img_1.jpg")

    # Act
    res = load_dog_bboxes(img_path, annotations_dir=str(tmp_path / "Annotation"))

    # Assert
    assert res == ((333, 500), [(25, 10, 276, 498)])
    assert load_dog_bboxes(str(tmp_path / "Images" / "missing" / "nope.jpg"), str(tmp_path / "Annotation")) is None


def test_transform_bboxes_matches_center_crop():
    # Arrange — wide 400x200 image with box covering the exact middle 200x200 square
    bboxes = [(100, 0, 300, 200)]

    # Act — crop_pct=1.0 resizes shortest edge (200) to 224 → 448x224, then center-crops [112:336]
    transformed = transform_bboxes(bboxes, orig_size=(400, 200), img_size=224, crop_pct=1.0)

    # Assert — middle square maps to full [0, 224] x [0, 224]
    assert len(transformed) == 1
    np.testing.assert_allclose(transformed[0], (0.0, 0.0, 224.0, 224.0), atol=1e-4)


@pytest.mark.parametrize("box,expected_mass", [
    ([(0, 0, 4, 4)],  1.0),    # entire attention concentrated in top-left quadrant
    ([(4, 4, 8, 8)],  0.0),    # box in empty bottom-right quadrant
    ([(0, 0, 2, 4)],  0.5),    # half of the hot quadrant
])
def test_bbox_attention_mass(box, expected_mass):
    # Arrange — uniform attention only in top-left 4x4 of an 8x8 map
    attn = np.zeros((8, 8), dtype=np.float32)
    attn[:4, :4] = 1.0

    # Act
    mass = bbox_attention_mass(attn, box)

    # Assert
    np.testing.assert_allclose(mass, expected_mass, atol=1e-6)


# ---------------------------------------------------------------------------
# Misclassification helpers & confusion matrix
# ---------------------------------------------------------------------------

def test_misclassification_and_breed_comparison():
    # Arrange
    targets = np.array([0, 0, 1, 1, 2])
    preds   = np.array([0, 2, 1, 1, 0])

    # Act
    wrong = find_misclassifications(preds, targets)
    pair_0 = find_breed_comparison(preds, targets, class_idx=0)
    pair_1 = find_breed_comparison(preds, targets, class_idx=1)

    # Assert
    np.testing.assert_array_equal(wrong, [1, 4])
    assert pair_0 == (0, 1)
    assert pair_1 is None  # class 1 had no errors


def test_confusion_matrix_top_pairs_and_per_class_acc():
    # Arrange
    y_true = np.array([0, 0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 2, 2])
    names  = ["chihuahua", "pug", "beagle"]

    # Act
    cm = confusion_matrix(y_true, y_pred, num_classes=3)
    pairs = top_confused_pairs(cm, class_names=names, top_k=2)
    accs = per_class_accuracy(cm, class_names=names)

    # Assert
    assert cm.sum() == len(y_true)
    assert pairs == [(2, "chihuahua", "pug"), (1, "pug", "beagle")]
    assert accs[0][2] == "chihuahua" and np.isclose(accs[0][0], 1 / 3)
    assert accs[-1][2] == "beagle" and np.isclose(accs[-1][0], 1.0)


# ---------------------------------------------------------------------------
# Plotting smoke tests (headless Agg backend)
# ---------------------------------------------------------------------------

def test_plotting_functions_render_and_save(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Arrange
    rng = np.random.default_rng(7)
    x = rng.uniform(-1.0, 1.0, (3, 32, 32)).astype(np.float32)
    img = tensor_to_image(x)
    attn = rng.random((4, 4)).astype(np.float32)
    heads = rng.random((4, 4, 4)).astype(np.float32)
    bboxes = [(4.0, 4.0, 28.0, 28.0)]
    cm = np.array([[5, 2, 0], [1, 6, 1], [0, 3, 4]], dtype=np.int64)
    history = {
        "train_loss": [2.0, 1.2], "val_loss": [2.1, 1.3],
        "train_acc": [0.3, 0.7],  "val_acc": [0.25, 0.65],
    }

    # Act
    out1 = str(tmp_path / "overlay.png")
    out2 = str(tmp_path / "heads.png")
    out3 = str(tmp_path / "compare.png")
    out4 = str(tmp_path / "cm.png")
    out5 = str(tmp_path / "curves.png")

    figs = [
        plot_attention_overlay(img, attn, bboxes=bboxes, title="Rollout", save_path=out1),
        plot_head_attention(img, heads, bboxes=bboxes, title="Heads", save_path=out2),
        plot_breed_comparison(img, attn, img, attn, "Beagle", "Pug", bboxes, bboxes, save_path=out3),
        plot_confusion_matrix(cm, ["a-Beagle", "b-Pug", "c-Husky"], top_n_confused=2, save_path=out4),
        plot_training_curves(history, save_path=out5),
    ]
    for fig in figs:
        plt.close(fig)

    # Assert
    for p in (out1, out2, out3, out4, out5):
        assert os.path.exists(p) and os.path.getsize(p) > 0
