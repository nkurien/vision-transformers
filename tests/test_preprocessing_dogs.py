"""Tests for load_dogs — uses a synthetic on-disk fixture, no real dataset required."""

import numpy as np
import pytest
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import (
    _VIT_MEAN,
    _VIT_STD,
    augment_batch,
    center_crop,
    extract_patches,
    load_dogs,
    load_dogs_lazy,
)
from vit import VisionTransformer


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _make_dataset(root, classes, images_per_class, img_h=32, img_w=32, seed=0):
    """Write random JPEG images into root/{class}/{i}.jpg."""
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    for cls in classes:
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(images_per_class):
            pixels = rng.integers(0, 256, (img_h, img_w, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(os.path.join(cls_dir, f"{i}.jpg"))


CONFIGS = [
    (["breed_a", "breed_b"],           5,  0.2),
    (["breed_x", "breed_y", "breed_z"],8,  0.25),
]


# ---------------------------------------------------------------------------
# Basic shape / split
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("classes,n_per_class,val_frac", CONFIGS)
def test_output_shapes(tmp_path, classes, n_per_class, val_frac):
    # Arrange
    root = str(tmp_path / "Images")
    _make_dataset(root, classes, n_per_class)
    n_val_per   = max(1, int(n_per_class * val_frac))
    n_train_per = n_per_class - n_val_per

    # Act
    X_train, y_train, X_val, y_val, class_names = load_dogs(
        root, img_size=16, val_fraction=val_frac
    )

    # Assert
    assert X_train.shape == (n_train_per * len(classes), 3, 16, 16)
    assert X_val.shape   == (n_val_per   * len(classes), 3, 16, 16)
    assert y_train.shape == (n_train_per * len(classes),)
    assert y_val.shape   == (n_val_per   * len(classes),)


@pytest.mark.parametrize("classes,n_per_class,val_frac", CONFIGS)
def test_class_names_sorted(tmp_path, classes, n_per_class, val_frac):
    # Arrange
    root = str(tmp_path / "Images")
    _make_dataset(root, classes, n_per_class)

    # Act
    _, _, _, _, class_names = load_dogs(root, img_size=16, val_fraction=val_frac)

    # Assert
    assert class_names == sorted(classes)


@pytest.mark.parametrize("classes,n_per_class,val_frac", CONFIGS)
def test_labels_in_range(tmp_path, classes, n_per_class, val_frac):
    # Arrange
    root = str(tmp_path / "Images")
    _make_dataset(root, classes, n_per_class)

    # Act
    _, y_train, _, y_val, class_names = load_dogs(root, img_size=16, val_fraction=val_frac)

    # Assert
    assert y_train.min() >= 0 and y_train.max() < len(class_names)
    assert y_val.min()   >= 0 and y_val.max()   < len(class_names)


@pytest.mark.parametrize("classes,n_per_class,val_frac", CONFIGS)
def test_dtypes(tmp_path, classes, n_per_class, val_frac):
    # Arrange
    root = str(tmp_path / "Images")
    _make_dataset(root, classes, n_per_class)

    # Act
    X_train, y_train, X_val, y_val, _ = load_dogs(root, img_size=16, val_fraction=val_frac)

    # Assert
    assert X_train.dtype == np.float32
    assert X_val.dtype   == np.float32
    assert y_train.dtype == np.int32
    assert y_val.dtype   == np.int32


# ---------------------------------------------------------------------------
# Normalisation & aspect-preserving bicubic resize + center crop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("img_size", [16, 32])
def test_vit_default_normalisation_range(tmp_path, img_size):
    """Default (0.5, 0.5, 0.5) normalisation maps uint8 [0, 255] to [-1, 1]."""
    # Arrange — black (0), mid-grey (128), and white (255) images
    root = str(tmp_path / "Images")
    cls_dir = os.path.join(root, "breed_a")
    os.makedirs(cls_dir, exist_ok=True)
    for idx, val in enumerate([0, 128, 255]):
        Image.fromarray(
            np.full((img_size, img_size, 3), val, dtype=np.uint8)
        ).save(os.path.join(cls_dir, f"{idx}.png"))

    # Act
    X_train, _, _, _, _ = load_dogs(root, img_size=img_size, val_fraction=0.0)

    # Assert — values lie strictly in [-1, 1] and match (v/255 - 0.5) / 0.5
    assert X_train.min() >= -1.0 - 1e-5
    assert X_train.max() <=  1.0 + 1e-5
    expected_vals = sorted((v / 255.0 - _VIT_MEAN[0]) / _VIT_STD[0] for v in (0, 128, 255))
    actual_vals = sorted(float(x.mean()) for x in X_train)
    np.testing.assert_allclose(actual_vals, expected_vals, atol=1e-3)


def test_non_square_image_preserves_aspect_ratio_and_center_crops(tmp_path):
    """A wide image with black outer bands and a white center square should keep the white center."""
    # Arrange — 32x64 (H=32, W=64) image: left/right 16px black, middle 32x32 white
    root = str(tmp_path / "Images")
    cls_dir = os.path.join(root, "breed_a")
    os.makedirs(cls_dir, exist_ok=True)
    pixels = np.zeros((32, 64, 3), dtype=np.uint8)
    pixels[:, 16:48, :] = 255
    Image.fromarray(pixels).save(os.path.join(cls_dir, "wide.png"))

    # Act — aspect-preserving resize + center crop keeps only the white center square
    X_train, _, _, _, _ = load_dogs(root, img_size=16, val_fraction=0.0, crop_pct=0.9)

    # Assert — center crop is all white (+1.0), whereas a squash resize would include black borders
    assert X_train.shape == (1, 3, 16, 16)
    np.testing.assert_allclose(X_train[0], 1.0, atol=1e-2)


def test_extract_patches_matches_vit_internal():
    # Arrange
    rng = np.random.default_rng(5)
    x = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)
    vit = VisionTransformer(
        img_size=32, patch_size=8, embed_dim=16,
        num_layers=1, num_heads=2, mlp_dim=32, num_classes=4,
    )

    # Act / Assert
    np.testing.assert_array_equal(extract_patches(x, 8), vit._extract_patches(x))


def test_load_dogs_lazy_matches_eager_load(tmp_path):
    # Arrange
    root = str(tmp_path / "Images")
    _make_dataset(root, ["breed_a", "breed_b"], images_per_class=5, img_h=24, img_w=32)

    # Act
    X_tr_e, y_tr_e, X_va_e, y_va_e, cls_e = load_dogs(root, img_size=16, val_fraction=0.2, seed=0)
    X_tr_l, y_tr_l, X_va_l, y_va_l, cls_l = load_dogs_lazy(root, img_size=16, val_fraction=0.2, seed=0)

    # Assert — identical splits, shapes, slice indexing, and fancy indexing
    assert cls_l == cls_e
    assert X_tr_l.shape == X_tr_e.shape
    assert X_va_l.shape == X_va_e.shape
    np.testing.assert_array_equal(y_tr_l, y_tr_e)
    np.testing.assert_array_equal(y_va_l, y_va_e)
    np.testing.assert_array_equal(X_tr_l[0:4], X_tr_e[0:4])
    idx = np.array([3, 0, 5, 1])
    np.testing.assert_array_equal(X_tr_l[idx], X_tr_e[idx])
    np.testing.assert_array_equal(X_va_l[:], X_va_e[:])


# ---------------------------------------------------------------------------
# max_per_class
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("max_per_class", [1, 2, 3])
def test_max_per_class_caps_samples(tmp_path, max_per_class):
    # Arrange — 3 classes, 10 images each
    classes = ["a", "b", "c"]
    root = str(tmp_path / "Images")
    _make_dataset(root, classes, images_per_class=10)

    # Act
    X_train, _, X_val, _, _ = load_dogs(
        root, img_size=8, val_fraction=0.2, max_per_class=max_per_class
    )

    # Assert — total samples <= max_per_class * num_classes
    assert len(X_train) + len(X_val) <= max_per_class * len(classes)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_missing_data_dir_raises(tmp_path):
    # Arrange
    bad_path = str(tmp_path / "does_not_exist")

    # Act / Assert
    with pytest.raises(FileNotFoundError):
        load_dogs(bad_path)


# ---------------------------------------------------------------------------
# center_crop
# ---------------------------------------------------------------------------

CROP_CONFIGS = [
    (2, 3,  8,  8, 6),
    (1, 1, 10, 12, 8),
    (4, 3, 16, 16, 14),
]


@pytest.mark.parametrize("B,C,H,W,crop_size", CROP_CONFIGS)
def test_center_crop_shape(B, C, H, W, crop_size):
    # Arrange
    x = np.random.rand(B, C, H, W).astype(np.float32)

    # Act
    out = center_crop(x, crop_size)

    # Assert
    assert out.shape == (B, C, crop_size, crop_size)


@pytest.mark.parametrize("B,C,H,W,crop_size", CROP_CONFIGS)
def test_center_crop_values(B, C, H, W, crop_size):
    # Arrange
    rng = np.random.default_rng(0)
    x = rng.random((B, C, H, W)).astype(np.float32)
    top  = (H - crop_size) // 2
    left = (W - crop_size) // 2

    # Act
    out = center_crop(x, crop_size)

    # Assert
    np.testing.assert_array_equal(out, x[:, :, top:top + crop_size, left:left + crop_size])


# ---------------------------------------------------------------------------
# augment_batch
# ---------------------------------------------------------------------------

AUGMENT_CONFIGS = [
    (4, 3,  8,  8, 6),
    (2, 1, 10, 10, 8),
    (1, 3, 16, 16, 14),
]


@pytest.mark.parametrize("B,C,H,W,crop_size", AUGMENT_CONFIGS)
def test_augment_batch_shape(B, C, H, W, crop_size):
    # Arrange
    x = np.random.rand(B, C, H, W).astype(np.float32)

    # Act
    out = augment_batch(x, crop_size)

    # Assert
    assert out.shape == (B, C, crop_size, crop_size)


@pytest.mark.parametrize("B,C,H,W,crop_size", AUGMENT_CONFIGS)
def test_augment_batch_dtype_preserved(B, C, H, W, crop_size):
    # Arrange
    x = np.random.rand(B, C, H, W).astype(np.float32)

    # Act
    out = augment_batch(x, crop_size)

    # Assert
    assert out.dtype == x.dtype


def test_augment_batch_output_is_valid_transform():
    """Each output must equal either the input crop or its horizontal flip."""
    # Arrange — crop_size == H == W eliminates crop-position randomness (randint(0,1)==0)
    B, C, size = 3, 2, 6
    x = np.arange(B * C * size * size, dtype=np.float32).reshape(B, C, size, size)

    for seed in range(20):
        np.random.seed(seed)

        # Act
        out = augment_batch(x, crop_size=size)

        # Assert — every image is either the original or h-flipped
        for i in range(B):
            is_normal  = np.allclose(out[i], x[i])
            is_flipped = np.allclose(out[i], x[i, :, :, ::-1])
            assert is_normal or is_flipped, f"seed={seed} image={i}: not a valid transform"


def test_augment_batch_crop_position_varies():
    """Different crop positions must be selected across calls when H > crop_size."""
    # Arrange — unique values so any positional difference shows up in the output
    x = np.arange(16 * 16, dtype=np.float32).reshape(1, 1, 16, 16)

    outputs = []
    for seed in range(30):
        np.random.seed(seed)
        outputs.append(augment_batch(x, crop_size=8)[0].copy())

    # Assert — not all crops are identical (crop position varies)
    assert not all(np.array_equal(outputs[0], o) for o in outputs[1:])


def test_augment_batch_flip_both_outcomes_occur():
    """Horizontal flip must fire sometimes and not fire other times."""
    # Arrange — single image, crop_size == image_size to isolate flip randomness
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    x_flip = x[0, :, :, ::-1]

    saw_normal = saw_flipped = False
    for seed in range(30):
        np.random.seed(seed)
        out = augment_batch(x, crop_size=4)
        if np.allclose(out[0], x[0]):
            saw_normal = True
        elif np.allclose(out[0], x_flip):
            saw_flipped = True
        if saw_normal and saw_flipped:
            break

    # Assert
    assert saw_normal,  "flip never skipped across 30 seeds"
    assert saw_flipped, "flip never fired across 30 seeds"


# ---------------------------------------------------------------------------
# augment_batch with pad > 0
# ---------------------------------------------------------------------------

PAD_CONFIGS = [
    (2, 3, 8, 8, 8, 4),    # square, pad=4
    (1, 1, 6, 6, 6, 2),    # single image, pad=2
    (4, 3, 10, 10, 10, 8), # larger pad
]


@pytest.mark.parametrize("B,C,H,W,crop_size,pad", PAD_CONFIGS)
def test_augment_batch_pad_shape(B, C, H, W, crop_size, pad):
    """pad > 0 with H == crop_size should still produce correct output shape."""
    # Arrange
    x = np.random.rand(B, C, H, W).astype(np.float32)

    # Act
    out = augment_batch(x, crop_size, pad=pad)

    # Assert
    assert out.shape == (B, C, crop_size, crop_size)


def test_augment_batch_pad_output_from_reflected_source():
    """Each output pixel must exist in the reflect-padded version of the input."""
    # Arrange — unique values per pixel, single image
    size, pad = 6, 4
    x = np.arange(size * size, dtype=np.float32).reshape(1, 1, size, size)
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='reflect')

    for seed in range(20):
        np.random.seed(seed)

        # Act
        out = augment_batch(x, crop_size=size, pad=pad)
        img = out[0, 0]  # (size, size)

        # Assert — every row in the output must appear somewhere in the padded source
        # (either normal or h-flipped, since augment_batch may flip)
        padded_2d = padded[0, 0]
        for r in range(size):
            row = img[r]
            found = False
            for pr in range(padded_2d.shape[0]):
                window = padded_2d[pr, :]
                # Check all possible horizontal slices (and their flips)
                for c in range(padded_2d.shape[1] - size + 1):
                    slc = window[c:c + size]
                    if np.allclose(row, slc) or np.allclose(row, slc[::-1]):
                        found = True
                        break
                if found:
                    break
            assert found, f"seed={seed} row={r}: output row not found in padded source"


def test_augment_batch_pad_crop_position_varies():
    """With pad > 0 and H == crop_size, different crops should be selected."""
    # Arrange — without padding, crop would always be the same (randint(0,1)==0)
    size, pad = 6, 4
    x = np.arange(size * size, dtype=np.float32).reshape(1, 1, size, size)

    outputs = []
    for seed in range(30):
        np.random.seed(seed)
        outputs.append(augment_batch(x, crop_size=size, pad=pad)[0].copy())

    # Assert — not all outputs identical (padding enables spatial jitter)
    assert not all(np.array_equal(outputs[0], o) for o in outputs[1:])

